#!/bin/sh
# Ng=2048 の 256 ノード測定（性能モデルの予測の検証用）をまとめて投入する
#   pm_ng2048_scale.sh を 6 本投げる: 4 条件 + heFFTe を p2p_plined にした GPU Slab・Pencil
#   （p2p 版も 16〜128 ノードで測っているので、256 ノードでもそろえておく）
#   1 本の上限は 15 分（256 ノード × 0.25 時間 = 最大 64 トークン、6 本で最大 384 トークン）
#   PM 法は 12 ステップだけなので 15 分で足りる見込み。足りなかったら WALL=00:25:00 で上書き
# 使い方（Particle-Mesh のディレクトリで）:
#   sh jobs/miyabi/submit_ng2048_n256.sh            # 既定の 6 本
#   sh jobs/miyabi/submit_ng2048_n256.sh gpu_slab   # 指定した条件だけ（p2p 版は gpu_slab_p2p, gpu_pencil_p2p）
# 性能モデルの予測（relay mesh 法なし、2026-12-31 時点）:
#   gpu_slab 0.115 s, gpu_pencil 0.108 s, cpu_ffte1d 0.169 s, cpu_ffte2d 0.126 s
#   （p2p 版もモデルでは同じ値。モデルは転置の通信方式を区別しない）
# 結果: runs/ng2048s_<COND>[_p2p_plined]_n256_*/summary.txt
set -e
N=256
WALL=${WALL:-00:15:00}
JOB=jobs/miyabi/pm_ng2048_scale.sh
ALL="gpu_slab gpu_pencil cpu_ffte1d cpu_ffte2d gpu_slab_p2p gpu_pencil_p2p"
for C in ${*:-$ALL}; do
  case $C in
    gpu_slab|gpu_pencil|cpu_ffte1d|cpu_ffte2d)
      qsub -l select=$N:mpiprocs=72:ompthreads=1 -l walltime=$WALL -v N=$N,COND=$C $JOB ;;
    gpu_slab_p2p|gpu_pencil_p2p)
      qsub -l select=$N:mpiprocs=72:ompthreads=1 -l walltime=$WALL \
        -v N=$N,COND=${C%_p2p},EXTRA_VARS=PM_HEFFTE_ALG=p2p_plined $JOB ;;
    *) echo "unknown condition: $C"; exit 2 ;;
  esac
done
