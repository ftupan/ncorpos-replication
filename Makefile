CFLAGS   = -O3 -Wall
OMPFLAGS = -O3 -march=native -fno-math-errno -Wall -fopenmp
NVFLAGS  = -O3 -arch=sm_90

all: ncorpos_seq ncorpos_omp ncorpos_cuda

ncorpos_seq: ncorpos_seq.c ncorpos_comum.h
	gcc $(CFLAGS) -o ncorpos_seq ncorpos_seq.c -lm

ncorpos_omp: ncorpos_omp.c ncorpos_comum.h
	gcc $(OMPFLAGS) -o ncorpos_omp ncorpos_omp.c -lm

ncorpos_cuda: ncorpos_cuda.cu ncorpos_comum.h
	nvcc $(NVFLAGS) -o ncorpos_cuda ncorpos_cuda.cu

clean:
	rm -f ncorpos_seq ncorpos_omp ncorpos_cuda cuda_u* cuda_rsqrt
