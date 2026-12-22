#!/bin/sh
#PBS -q regular-g
#PBS -l select=1:mpiprocs=1:ompthreads=1
#PBS -l walltime=00:15:00
#PBS -W group_list=gu99
#PBS -j oe

# 性能モデル用: GPU の FFT の「計算だけ」の時間を 1 GPU で測る（tools/model/cufft_local_bench.cu）
#   P プロセスで分担したときの 1 プロセスぶんの 1 次元 FFT を cuFFT で実行する（通信なし）
#   FFT の区間の実測からこれを引くと、heFFTe の中の通信と詰め替えの時間が分かる
# 事前にビルド（ログインノードで 1 回）: make -f tools/model/Makefile.miyabi
# 投入: qsub jobs/miyabi/model_cufft.sh
# 結果: runs/model_cufft_*/cufft.txt
module load nvidia/25.9 nv-hpcx/25.9
PM=/work/gu99/u99001/Particle-Mesh
cd $PM
OUT=$PM/runs/model_cufft_$(date +%Y%m%d_%H%M)_${PBS_JOBID%%.*}
mkdir -p $OUT
for P in 16 32 64 128; do ./cufft_local_bench --ng 2048 --p $P --reps 10 >> $OUT/cufft.txt 2>&1; done
for P in 8 16 32 64;   do ./cufft_local_bench --ng 1024 --p $P --reps 10 >> $OUT/cufft.txt 2>&1; done
echo "# exit=$?" >> $OUT/cufft.txt
echo "result: $OUT/cufft.txt"
