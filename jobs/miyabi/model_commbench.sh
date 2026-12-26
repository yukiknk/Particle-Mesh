#!/bin/sh
#PBS -q regular-g
#PBS -l walltime=00:20:00
#PBS -W group_list=gu99
#PBS -j oe

# 性能モデル用: 通信の基本性能（遅延 alpha と帯域 B）を測る（tools/model/commbench.cpp）
#   MODE=gpu : 1 ノード 1 プロセス、GPU のメモリから送る（GPU 版の PM と同じ置き方）
#   MODE=cpu : 1 ノード 2 プロセス、CPU のメモリから送る（CPU 版の PM と同じ置き方）
#   測るもの: pingpong（ノード内・ノード間）、alltoall（k 個ずつの集団と全体）、
#             sparse alltoallv（各プロセスが m 個の相手にだけ送る。データ変換の通信に対応）
# 事前にビルド（ログインノードで 1 回）: make -f tools/model/Makefile.miyabi
# 投入（N はノード数。16・32・64・128）:
#   for N in 16 32 64 128; do for M in gpu cpu; do
#     qsub -l select=$N:mpiprocs=72:ompthreads=1 -v N=$N,MODE=$M jobs/miyabi/model_commbench.sh; done; done
#   DENSE_V=1 を付けると、同じ量を MPI_Alltoallv でも測る（heFFTe の転置と同じ関数）: -v N=128,MODE=gpu,DENSE_V=1
# 結果: runs/model_comm_<MODE>_n<N>_*/commbench.txt
module load nvidia/25.9 nv-hpcx/25.9
PM=/work/gu99/u99001/Particle-Mesh
cd $PM
N=${N:?N=ノード数 を指定}; MODE=${MODE:?MODE=gpu|cpu を指定}
case $MODE in
  gpu) PPN=1; BIN="./commbench_gpu --gpu" ;;
  cpu) PPN=2; BIN="./commbench_host" ;;
  *) echo "unknown MODE=$MODE"; exit 2 ;;
esac
P=$((N * PPN))
# 集団の大きさ k と相手の数 m（P より小さいものだけ使う）
SUBS=""; for k in 2 4 8 16 32 64 128; do [ $k -lt $P ] && SUBS="$SUBS${SUBS:+,}$k"; done
SPARSE=""; for m in 2 4 8 16 32 64; do [ $m -lt $P ] && SPARSE="$SPARSE${SPARSE:+,}$m"; done
OUT=$PM/runs/model_comm_${MODE}_n${N}_$(date +%Y%m%d_%H%M)_${PBS_JOBID%%.*}
mkdir -p $OUT
echo "# nodes=$N ppn=$PPN P=$P mode=$MODE subs=$SUBS sparse=$SPARSE" > $OUT/commbench.txt
mpiexec -n $P --map-by ppr:${PPN}:node:PE=$((72 / PPN)) --bind-to core \
  $BIN --subs "$SUBS" --sparse "$SPARSE" --reps 5 ${DENSE_V:+--dense-v} >> $OUT/commbench.txt 2>&1
echo "# exit=$?" >> $OUT/commbench.txt
echo "result: $OUT/commbench.txt"
