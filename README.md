# [Re] Fast N-Body Simulation with CUDA

Independent replication of

> L. Nyland, M. Harris and J. Prins. *Fast N-Body Simulation with CUDA*.
> In H. Nguyen (ed.), **GPU Gems 3**, chapter 31, pp. 677–695. Addison-Wesley, 2007.
> <https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda>

submitted to [ReScience C](https://rescience.github.io).
The code was written from the description in the chapter only; the source code
distributed with the book and the CUDA SDK `nbody` sample were not consulted.

Identifiers and comments in the source code are in Portuguese
(*corpos* = bodies, *passos* = steps, *bloco* = block, *massa* = mass,
*desenrolar* = unroll, *soma de verificação* = checksum).

## Contents

| File | Description |
|---|---|
| `ncorpos_comum.h` | Shared code: data structure (structure of arrays), deterministic initial conditions, kinetic energy, checksum, report |
| `ncorpos_seq.c` | Serial C version (reference) |
| `ncorpos_omp.c` | OpenMP version (one parallel region, `omp for schedule(runtime)`, `omp simd reduction`) |
| `ncorpos_cuda.cu` | CUDA version with three force kernels: naive, tiled (shared memory) and tiled with *q* threads per body |
| `replicar.sh` | Runs all experiments (E1–E5) and writes `replicacao.csv` |
| `analisar.py` | Produces the figures and LaTeX tables of the article from `replicacao.csv` |
| `resultados/replicacao.csv` | Raw measurements used in the article |

## Requirements

- GCC with OpenMP support (tested with GCC 11)
- CUDA Toolkit (tested with CUDA 12.4) and an NVIDIA GPU; the Makefile targets `sm_90` (H100). Change `-arch` for other GPUs.
- Python 3 with pandas and matplotlib (analysis only)

## Build

```bash
make
```

## Run

```bash
./ncorpos_seq  <bodies> <steps>
OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic,64 ./ncorpos_omp <bodies> <steps>
./ncorpos_cuda <bodies> <steps> [block=256] [mode=1] [q=1]
#   mode 0 = naive, 1 = tiled (shared memory), 2 = tiled with q threads per body
```

Compile-time options of the CUDA version:

```bash
nvcc -O3 -arch=sm_90 -DDESENROLAR=4 ...   # unroll factor of the inner loop (default 8)
nvcc -O3 -arch=sm_90 -DUSAR_RSQRT ...     # use rsqrtf, as in the original chapter
```

Each run prints a human-readable report and one CSV line:
`CSV,version,N,steps,threads_or_block,time_s,GFLOPs,energy_error,checksum`.
GFLOP/s use the convention of the original chapter: 20 floating-point operations per interaction.

## Verification

Every run reports the relative change of the total energy (≈ 1e-6) and a checksum
of the final positions. For the same number of bodies and steps the checksum is the
same in all versions, for example:

```bash
./ncorpos_seq 8192 5 | grep Soma                 # 9217.356449
OMP_NUM_THREADS=8 ./ncorpos_omp 8192 5 | grep Soma   # 9217.356449
./ncorpos_cuda 8192 5 256 1 | grep Soma          # 9217.356449
```

## Reproducing the experiments

```bash
make ncorpos_seq ncorpos_omp
nohup bash replicar.sh 0 > replicar.log 2>&1 &   # 0 = GPU index
python3 analisar.py replicacao.csv <article_folder>
```

Measurements in the article were taken on an NVIDIA H100 and two Intel Xeon Platinum 8480C
processors (shared server, vLab, Federal University of Santa Catarina).

## Use of AI

The code was developed with the assistance of an AI assistant (Claude, Anthropic).
The author reviewed, compiled and ran all code and validated every result.

## License

MIT (see `LICENSE`).
