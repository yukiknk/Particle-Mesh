// 性能モデル用の通信ベンチマーク（Miyabi-G）
//   pingpong : 2 プロセス間の往復から 1 回の通信の時間（遅延 alpha と帯域 B）を求める
//   alltoall : k プロセスの集団（world を連番で k 個ずつに分割）で MPI_Alltoall の時間を測る
//   alltoallv: alltoall と同じ集団・同じ量を MPI_Alltoallv で送る（heFFTe の転置と同じ関数。--dense-v のとき）
//   sparse   : world で各プロセスが m 個の相手（rank+1..rank+m）にだけ送る MPI_Alltoallv の時間を測る
//              （データ変換の通信の「相手の数 m」に対応）
// 時間は各試行で集団内の最大値をとり、試行の中央値を出す。
// 使い方: commbench [--gpu] [--subs 4,8,16] [--sparse 2,4,8,16] [--max-buf BYTES] [--reps N]
//   --gpu       送受信バッファを GPU のメモリに置く（GPU-aware MPI）
//   --max-buf   1 プロセスの送信バッファの上限（既定 2 GiB）
#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

static bool g_gpu = false;

static void* buf_alloc(size_t n) {
    void* p = nullptr;
#ifdef USE_CUDA
    if (g_gpu) {
        if (cudaMalloc(&p, n) != cudaSuccess) { std::fprintf(stderr, "cudaMalloc failed (%zu)\n", n); MPI_Abort(MPI_COMM_WORLD, 1); }
        cudaMemset(p, 1, n);
        cudaDeviceSynchronize();
        return p;
    }
#endif
    p = std::malloc(n);
    if (!p) { std::fprintf(stderr, "malloc failed (%zu)\n", n); MPI_Abort(MPI_COMM_WORLD, 1); }
    std::memset(p, 1, n);
    return p;
}
static void buf_free(void* p) {
#ifdef USE_CUDA
    if (g_gpu) { cudaFree(p); return; }
#endif
    std::free(p);
}

static std::vector<long> parse_list(const char* s) {
    std::vector<long> v; std::string t(s); size_t pos = 0;
    while (pos < t.size()) { size_t q = t.find(',', pos); if (q == std::string::npos) q = t.size();
        v.push_back(std::atol(t.substr(pos, q - pos).c_str())); pos = q + 1; }
    return v;
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end()); size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
// 集団 comm での最大値（全員が同じ値を得る）
static double cmax(double t, MPI_Comm comm) { double m; MPI_Allreduce(&t, &m, 1, MPI_DOUBLE, MPI_MAX, comm); return m; }

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    std::vector<long> subs, sparse; size_t max_buf = 2ull << 30; int reps = 5; bool dense_v = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--gpu")) g_gpu = true;
        else if (!std::strcmp(argv[i], "--dense-v")) dense_v = true;
        else if (!std::strcmp(argv[i], "--subs") && i + 1 < argc) subs = parse_list(argv[++i]);
        else if (!std::strcmp(argv[i], "--sparse") && i + 1 < argc) sparse = parse_list(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-buf") && i + 1 < argc) max_buf = std::strtoull(argv[++i], nullptr, 10);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
#ifdef USE_CUDA
    if (g_gpu) { int nd = 0; cudaGetDeviceCount(&nd); if (nd > 0) cudaSetDevice(rank % nd); }
#else
    if (g_gpu) { if (rank == 0) std::fprintf(stderr, "--gpu needs USE_CUDA build\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
#endif
    // ノード名（ノード内かノード間かの確認用）
    char host[MPI_MAX_PROCESSOR_NAME]; int hl; MPI_Get_processor_name(host, &hl);
    std::vector<char> hosts(size * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        std::printf("# commbench ranks=%d mem=%s reps=%d max_buf=%zu\n", size, g_gpu ? "gpu" : "host", reps, max_buf);
        std::printf("# rank0=%s rank1=%s rank_last=%s\n", &hosts[0], size > 1 ? &hosts[MPI_MAX_PROCESSOR_NAME] : "-",
                    &hosts[(size - 1) * MPI_MAX_PROCESSOR_NAME]);
    }

    // ---- pingpong: (0,1) と (0,last)。1ppn ならどちらもノード間、2ppn なら (0,1) はノード内 ----
    {
        const size_t maxb = 256ull << 20;
        void* sb = buf_alloc(maxb); void* rb = buf_alloc(maxb);
        std::vector<int> peers = {1}; if (size - 1 != 1) peers.push_back(size - 1);
        for (int peer : peers) {
            if (peer >= size) continue;
            for (size_t b = 8; b <= maxb; b *= 4) {
                int n = b <= (1 << 20) ? 50 : 10;
                std::vector<double> ts;
                for (int it = -2; it < n; ++it) {
                    MPI_Barrier(MPI_COMM_WORLD);
                    double t0 = MPI_Wtime();
                    if (rank == 0) { MPI_Send(sb, (int)b, MPI_BYTE, peer, 0, MPI_COMM_WORLD); MPI_Recv(rb, (int)b, MPI_BYTE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
                    else if (rank == peer) { MPI_Recv(rb, (int)b, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE); MPI_Send(sb, (int)b, MPI_BYTE, 0, 0, MPI_COMM_WORLD); }
                    double t = (MPI_Wtime() - t0) / 2;
                    if (it >= 0) ts.push_back(t);
                }
                if (rank == 0) std::printf("pingpong peer=%d same_node=%d bytes=%zu t=%.6e\n", peer,
                    (int)!std::strcmp(&hosts[0], &hosts[peer * MPI_MAX_PROCESSOR_NAME]), b, median(ts));
            }
        }
        buf_free(sb); buf_free(rb);
        if (rank == 0) std::fflush(stdout);
    }

    // ---- alltoall: k 個ずつの集団（連番）と world ----
    std::vector<long> ks = subs; ks.push_back(size);
    for (long k : ks) {
        if (k < 2 || k > size || size % k) continue;
        MPI_Comm comm; MPI_Comm_split(MPI_COMM_WORLD, rank / k, rank, &comm);
        size_t cap = std::min<size_t>(256ull << 20, max_buf / k);
        void* sb = buf_alloc(cap * k); void* rb = buf_alloc(cap * k);
        for (size_t s = 1024; s <= cap; s *= 4) {
            std::vector<double> ts;
            for (int it = -1; it < reps; ++it) {
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                MPI_Alltoall(sb, (int)s, MPI_BYTE, rb, (int)s, MPI_BYTE, comm);
                double t = cmax(MPI_Wtime() - t0, MPI_COMM_WORLD);
                if (it >= 0) ts.push_back(t);
            }
            if (rank == 0) { std::printf("alltoall k=%ld bytes_per_peer=%zu t=%.6e\n", k, s, median(ts)); std::fflush(stdout); }
            if (dense_v) {   // 同じ量を Alltoallv で
                std::vector<int> cnt(k, (int)s), dsp(k);
                for (long r = 0; r < k; ++r) dsp[r] = (int)(r * s);
                std::vector<double> tv;
                for (int it = -1; it < reps; ++it) {
                    MPI_Barrier(MPI_COMM_WORLD);
                    double t0 = MPI_Wtime();
                    MPI_Alltoallv(sb, cnt.data(), dsp.data(), MPI_BYTE, rb, cnt.data(), dsp.data(), MPI_BYTE, comm);
                    double t = cmax(MPI_Wtime() - t0, MPI_COMM_WORLD);
                    if (it >= 0) tv.push_back(t);
                }
                if (rank == 0) { std::printf("alltoallv k=%ld bytes_per_peer=%zu t=%.6e\n", k, s, median(tv)); std::fflush(stdout); }
            }
        }
        buf_free(sb); buf_free(rb); MPI_Comm_free(&comm);
    }

    // ---- sparse alltoallv: world で各プロセスが m 個の相手にだけ送る ----
    for (long m : sparse) {
        if (m < 1 || m >= size) continue;
        size_t cap = std::min<size_t>(256ull << 20, max_buf / m);
        void* sb = buf_alloc(cap * m); void* rb = buf_alloc(cap * m);
        std::vector<int> sc(size), sd(size), rc(size), rd(size);
        for (size_t s = 1024; s <= cap; s *= 4) {
            std::fill(sc.begin(), sc.end(), 0); std::fill(rc.begin(), rc.end(), 0);
            for (long j = 1; j <= m; ++j) {
                sc[(rank + j) % size] = (int)s;            // rank+1..rank+m に送る
                rc[(rank - j + size) % size] = (int)s;     // rank-1..rank-m から受ける
            }
            int o = 0; for (int r = 0; r < size; ++r) { sd[r] = o; o += sc[r]; }
            o = 0; for (int r = 0; r < size; ++r) { rd[r] = o; o += rc[r]; }
            std::vector<double> ts;
            for (int it = -1; it < reps; ++it) {
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                MPI_Alltoallv(sb, sc.data(), sd.data(), MPI_BYTE, rb, rc.data(), rd.data(), MPI_BYTE, MPI_COMM_WORLD);
                double t = cmax(MPI_Wtime() - t0, MPI_COMM_WORLD);
                if (it >= 0) ts.push_back(t);
            }
            if (rank == 0) { std::printf("sparse m=%ld bytes_per_peer=%zu t=%.6e\n", m, s, median(ts)); std::fflush(stdout); }
        }
        buf_free(sb); buf_free(rb);
    }
    MPI_Finalize();
    return 0;
}
