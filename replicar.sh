#!/bin/bash
# replicar.sh — experimentos da replicação de Nyland, Harris e Prins (2007).
# uso: nohup bash replicar.sh 0 > replicar.log 2>&1 &      (0 = índice da GPU)
#
#  E1: tamanho do tile p x N           (Fig. 31-6 e 31-7 do original)
#  E2: fator de desenrolamento         (Fig. 31-5)
#  E3: q threads por corpo, N pequeno  (Fig. 31-8)
#  E4: rsqrtf x 1.0f/sqrtf             (escolha de implementação do original)
#  E5: referência de CPU (seq e OpenMP), se os executáveis estiverem na pasta
GPU=${1:-0}
REP=3
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_PLACES=cores OMP_PROC_BIND=close

carga()   { cut -d" " -f1 /proc/loadavg; }
uso_gpu() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i $GPU 2>/dev/null | head -1; }
csv()     { grep "^CSV" | sed "s/^CSV,//; s/\$/,$1,$(uso_gpu),$(carga)/" >> replicacao.csv; }

# passos por N: N pequeno precisa de mais passos para o tempo ser medível
passos_para() {
    if   [ $1 -le 4096 ];  then echo 1000
    elif [ $1 -le 16384 ]; then echo 200
    else                        echo 20
    fi
}

echo "versao,n,passos,bloco,tempo,gflops,erro,soma,experimento,uso_gpu,carga" > replicacao.csv

echo "== compilando variantes $(date)"
for U in 1 2 4 8 16 32; do
    nvcc -O3 -arch=sm_90 -DDESENROLAR=$U -o cuda_u$U ncorpos_cuda.cu || exit 1
done
nvcc -O3 -arch=sm_90 -DUSAR_RSQRT -o cuda_rsqrt ncorpos_cuda.cu || exit 1

echo "== E1 tamanho do tile x N $(date)"
for n in 1024 2048 4096 8192 16384 32768 65536 131072 262144; do
    P=$(passos_para $n)
    for p in 32 64 128 256 512; do
        for r in $(seq $REP); do
            ./cuda_u8 $n $P $p 1 | csv "E1_tile"
        done
    done
    for r in $(seq $REP); do
        ./cuda_u8 $n $P 128 0 | csv "E1_simples"
    done
done

echo "== E2 desenrolamento $(date)"
for n in 16384 65536; do
    P=$(passos_para $n)
    for U in 1 2 4 8 16 32; do
        for r in $(seq $REP); do
            ./cuda_u$U $n $P 256 1 | csv "E2_u$U"
        done
    done
done

echo "== E3 varias threads por corpo $(date)"
for n in 1024 2048 4096 8192 16384; do
    P=$(passos_para $n)
    for p in 64 128; do
        for q in 1 2 4 8; do
            for r in $(seq $REP); do
                ./cuda_u8 $n $P $p 2 $q | csv "E3_p${p}_q$q"
            done
        done
    done
done

echo "== E4 rsqrtf $(date)"
for n in 16384 65536 262144; do
    P=$(passos_para $n)
    for r in $(seq $REP); do
        ./cuda_u8    $n $P 256 1 | csv "E4_sqrt"
        ./cuda_rsqrt $n $P 256 1 | csv "E4_rsqrt"
    done
done

if [ -x ./ncorpos_seq ] && [ -x ./ncorpos_omp ]; then
    echo "== E5 referencia de CPU $(date)"
    for n in 16384 32768; do
        for r in $(seq $REP); do
            ./ncorpos_seq $n 5 | csv "E5_seq"
            for t in 1 28 56; do
                OMP_SCHEDULE=dynamic,64 OMP_NUM_THREADS=$t ./ncorpos_omp $n 5 | csv "E5_omp_t$t"
            done
            ./cuda_u8 $n 20 256 1 | csv "E5_gpu"
        done
    done
fi

echo "== FIM $(date)"
