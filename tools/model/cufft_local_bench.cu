// 性能モデル用: 1 プロセスが FFT の中で行う「計算だけ」の時間を 1 GPU で測る（通信なし）
//   P プロセスで Ng^3 の実数→複素数 3 次元 FFT を分担したときの、1 プロセスあたりの 1 次元 FFT の量を再現する
//     順変換: 実数→複素数（長さ Ng）を Ng^2/P 本 + 複素数→複素数（長さ Ng）を (Ng/2+1)*Ng/P 本 × 2 軸
//     逆変換: その逆（複素数→複素数 × 2 軸 + 複素数→実数）
//   heFFTe の中で実際に使う並び（ストライド）とは違い、ここでは連続した配列で測る（目安の値）
//   あわせて、複素数の配列 1 個分の GPU 内コピー（詰め替え 1 回分の目安）も測る
// 使い方: cufft_local_bench --ng 2048 --p 16 [--reps 10]
#include <cufft.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)
#define CF(x) do { cufftResult r = (x); if (r != CUFFT_SUCCESS) { std::fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)r, __FILE__, __LINE__); std::exit(1); } } while (0)

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end()); size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    long long ng = 2048, p = 16; int reps = 10;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--ng") && i + 1 < argc) ng = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--p") && i + 1 < argc) p = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    const long long nh = ng / 2 + 1;
    const long long nr = ng * ng / p;           // 実数→複素数の本数
    const long long nc = nh * ng / p;           // 複素数→複素数の本数（1 軸あたり）
    if ((ng * ng) % p || (nh * ng) % p) { /* 端数は切り捨て（目安） */ }
    const size_t real_bytes = sizeof(double) * (size_t)nr * ng;
    const size_t cplx_bytes = sizeof(cufftDoubleComplex) * (size_t)nr * nh;   // = nc*ng 本ぶんとほぼ同じ
    double* d_r; cufftDoubleComplex* d_c; cufftDoubleComplex* d_c2;
    CK(cudaMalloc(&d_r, real_bytes)); CK(cudaMalloc(&d_c, cplx_bytes)); CK(cudaMalloc(&d_c2, cplx_bytes));
    CK(cudaMemset(d_r, 0, real_bytes)); CK(cudaMemset(d_c, 0, cplx_bytes));

    long long n[1] = {ng};
    size_t ws;
    cufftHandle pr2c, pc2r, pc2c;
    CF(cufftCreate(&pr2c)); CF(cufftCreate(&pc2r)); CF(cufftCreate(&pc2c));
    long long inr[1] = {ng}, onr[1] = {nh};
    CF(cufftMakePlanMany64(pr2c, 1, n, inr, 1, ng, onr, 1, nh, CUFFT_D2Z, nr, &ws));
    CF(cufftMakePlanMany64(pc2r, 1, n, onr, 1, nh, inr, 1, ng, CUFFT_Z2D, nr, &ws));
    const long long ncc = std::min(nc, (long long)(cplx_bytes / sizeof(cufftDoubleComplex) / ng));
    CF(cufftMakePlanMany64(pc2c, 1, n, nullptr, 1, ng, nullptr, 1, ng, CUFFT_Z2Z, ncc, &ws));

    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto timeit = [&](auto f) {
        std::vector<double> ts;
        for (int it = -2; it < reps; ++it) {
            CK(cudaEventRecord(e0)); f(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (it >= 0) ts.push_back(ms * 1e-3);
        }
        return median(ts);
    };
    double t_r2c = timeit([&] { CF(cufftExecD2Z(pr2c, d_r, d_c)); });
    double t_c2c = timeit([&] { CF(cufftExecZ2Z(pc2c, d_c, d_c, CUFFT_FORWARD)); });
    double t_c2ci = timeit([&] { CF(cufftExecZ2Z(pc2c, d_c, d_c, CUFFT_INVERSE)); });
    double t_c2r = timeit([&] { CF(cufftExecZ2D(pc2r, d_c, d_r)); });
    double t_cp = timeit([&] { CK(cudaMemcpyAsync(d_c2, d_c, cplx_bytes, cudaMemcpyDeviceToDevice)); });
    double fwd = t_r2c + 2 * t_c2c, inv = 2 * t_c2ci + t_c2r;
    std::printf("cufft ng=%lld p=%lld lines_r2c=%lld lines_c2c=%lld fwd=%.6e inv=%.6e r2c=%.6e c2c=%.6e c2c_inv=%.6e c2r=%.6e copy_cplx=%.6e cplx_bytes=%zu\n",
                ng, p, nr, ncc, fwd, inv, t_r2c, t_c2c, t_c2ci, t_c2r, t_cp, cplx_bytes);
    cufftDestroy(pr2c); cufftDestroy(pc2r); cufftDestroy(pc2c);
    cudaFree(d_r); cudaFree(d_c); cudaFree(d_c2);
    return 0;
}
