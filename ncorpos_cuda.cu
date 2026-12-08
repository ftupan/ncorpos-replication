/* ncorpos_cuda.cu — versão CUDA da simulação de N corpos (versão da replicação).
 * Uma thread por corpo. Três kernels de força:
 *   modo 0: simples (cada thread lê todos os corpos da memória global);
 *   modo 1: memória compartilhada (tiling: o bloco carrega p corpos, __syncthreads, todos calculam);
 *   modo 2: tiling com q threads por corpo (a linha de cada corpo é dividida em q segmentos),
 *           como na Seção 31.4.1 de Nyland, Harris e Prins (2007).
 * Opções de compilação: -DDESENROLAR=<n> (fator de desenrolamento do laço interno, padrão 8)
 *                       -DUSAR_RSQRT     (usa rsqrtf em vez de 1.0f/sqrtf, como no original).
 * Kernels na mesma fila garantem a ordem forças -> mover. Memória unificada (cudaMallocManaged);
 * energia potencial na GPU em double com atomicAdd.
 * Uso: ./ncorpos_cuda <corpos> <passos> [bloco=256] [modo=1] [q=1]
 */
#include <time.h>
#include "ncorpos_comum.h"

#ifndef DESENROLAR
#define DESENROLAR 8                  /* fator de desenrolamento (padrão 8) */
#endif
#define PRAGMA(x) _Pragma(#x)
#define DESENROLA(n) PRAGMA(unroll n)

double tempo_atual(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ---------- modo 0: kernel simples ---------- */
__global__ void calcular_forcas(Corpos c){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < c.n){
        float xi = c.x[i], yi = c.y[i], zi = c.z[i];
        float axi = 0.0f, ayi = 0.0f, azi = 0.0f;

        for(int j = 0; j < c.n; j++){
            float dx = c.x[j] - xi;
            float dy = c.y[j] - yi;
            float dz = c.z[j] - zi;
            float dist2 = dx * dx + dy * dy + dz * dz + EPS2;
#ifdef USAR_RSQRT
            float inv = rsqrtf(dist2);
#else
            float inv = 1.0f / sqrtf(dist2);
#endif
            float inv3 = inv * inv * inv;
            float s = c.massa[j] * inv3;
            axi += dx * s;
            ayi += dy * s;
            azi += dz * s;
        }
        c.ax[i] = axi;  c.ay[i] = ayi;  c.az[i] = azi;
    }
}

/* ---------- modo 1: memória compartilhada (tiling) ---------- */
__global__ void calcular_forcas_tile(Corpos c){
    extern __shared__ float caixa[];              /* tamanho definido no lançamento */
    float *cx = caixa;                            /* 4 gavetas de "bloco" floats */
    float *cy = caixa + blockDim.x;
    float *cz = caixa + 2 * blockDim.x;
    float *cm = caixa + 3 * blockDim.x;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float xi = 0.0f, yi = 0.0f, zi = 0.0f;
    if(i < c.n){ xi = c.x[i]; yi = c.y[i]; zi = c.z[i]; }
    float axi = 0.0f, ayi = 0.0f, azi = 0.0f;

    for(int inicio = 0; inicio < c.n; inicio += blockDim.x){
        /* 1) cada thread busca UM corpo */
        int j = inicio + threadIdx.x;
        if(j < c.n){
            cx[threadIdx.x] = c.x[j];  cy[threadIdx.x] = c.y[j];
            cz[threadIdx.x] = c.z[j];  cm[threadIdx.x] = c.massa[j];
        } else {                                  /* caixa incompleta: corpo de massa 0 */
            cx[threadIdx.x] = 0.0f;  cy[threadIdx.x] = 0.0f;
            cz[threadIdx.x] = 0.0f;  cm[threadIdx.x] = 0.0f;
        }
        __syncthreads();                          /* 2) caixa completa? */

        /* 3) todo mundo calcula lendo da caixa */
        DESENROLA(DESENROLAR)
        for(int k = 0; k < blockDim.x; k++){
            float dx = cx[k] - xi;
            float dy = cy[k] - yi;
            float dz = cz[k] - zi;
            float dist2 = dx * dx + dy * dy + dz * dz + EPS2;
#ifdef USAR_RSQRT
            float inv = rsqrtf(dist2);            /* como no Nyland */
#else
            float inv = 1.0f / sqrtf(dist2);
#endif
            float s = cm[k] * inv * inv * inv;
            axi += dx * s;
            ayi += dy * s;
            azi += dz * s;
        }
        __syncthreads();                          /* 4) todo mundo terminou de ler? */
    }

    if(i < c.n){ c.ax[i] = axi;  c.ay[i] = ayi;  c.az[i] = azi; }
}

/* ---------- modo 2: tiling com q threads por corpo ----------
 * Cada bloco tem p x q threads: p corpos, e a linha de cada corpo é
 * dividida em q segmentos. No fim, as q somas parciais são juntadas. */
__global__ void calcular_forcas_tile_q(Corpos c){
    extern __shared__ float caixa[];
    int p = blockDim.x, q = blockDim.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    float *cx = caixa + ty * 4 * p;               /* cada segmento tem a sua caixa */
    float *cy = cx + p, *cz = cx + 2 * p, *cm = cx + 3 * p;

    int i = blockIdx.x * p + tx;
    float xi = 0.0f, yi = 0.0f, zi = 0.0f;
    if(i < c.n){ xi = c.x[i]; yi = c.y[i]; zi = c.z[i]; }
    float axi = 0.0f, ayi = 0.0f, azi = 0.0f;

    for(int base = 0; base < c.n; base += p * q){
        int j = base + ty * p + tx;
        if(j < c.n){ cx[tx] = c.x[j]; cy[tx] = c.y[j]; cz[tx] = c.z[j]; cm[tx] = c.massa[j]; }
        else       { cx[tx] = 0.0f;   cy[tx] = 0.0f;   cz[tx] = 0.0f;   cm[tx] = 0.0f; }
        __syncthreads();

        DESENROLA(DESENROLAR)
        for(int k = 0; k < p; k++){
            float dx = cx[k] - xi;
            float dy = cy[k] - yi;
            float dz = cz[k] - zi;
            float dist2 = dx * dx + dy * dy + dz * dz + EPS2;
#ifdef USAR_RSQRT
            float inv = rsqrtf(dist2);
#else
            float inv = 1.0f / sqrtf(dist2);
#endif
            float s = cm[k] * inv * inv * inv;
            axi += dx * s;  ayi += dy * s;  azi += dz * s;
        }
        __syncthreads();
    }

    /* juntar as q somas parciais de cada corpo (reaproveita a memória da caixa) */
    float *sx = caixa, *sy = caixa + p * q, *sz = caixa + 2 * p * q;
    sx[ty * p + tx] = axi;  sy[ty * p + tx] = ayi;  sz[ty * p + tx] = azi;
    __syncthreads();
    if(ty == 0 && i < c.n){
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        for(int s = 0; s < q; s++){ ax += sx[s * p + tx]; ay += sy[s * p + tx]; az += sz[s * p + tx]; }
        c.ax[i] = ax;  c.ay[i] = ay;  c.az[i] = az;
    }
}

__global__ void mover_corpos(Corpos c){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < c.n){
        c.vx[i] += c.ax[i] * DT;
        c.vy[i] += c.ay[i] * DT;
        c.vz[i] += c.az[i] * DT;
        c.x[i]  += c.vx[i] * DT;
        c.y[i]  += c.vy[i] * DT;
        c.z[i]  += c.vz[i] * DT;
    }
}

__global__ void kernel_energia_potencial(Corpos c, double *total){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < c.n){
        double minha = 0.0;
        for(int j = i + 1; j < c.n; j++){
            double dx = c.x[j] - c.x[i];
            double dy = c.y[j] - c.y[i];
            double dz = c.z[j] - c.z[i];
            minha -= (double) c.massa[i] * c.massa[j]
                     / sqrt(dx * dx + dy * dy + dz * dz + EPS2);
        }
        atomicAdd(total, minha);        /* cofrinho com cadeado */
    }
}

double energia_potencial_gpu(Corpos c, int grade, int bloco){
    double *total;
    cudaMallocManaged(&total, sizeof(double));
    *total = 0.0;
    kernel_energia_potencial<<<grade, bloco>>>(c, total);
    cudaDeviceSynchronize();            /* espera antes de ler o resultado */
    double resultado = *total;
    cudaFree(total);
    return resultado;
}

void corpos_alocar_gpu(Corpos *c, int n){
    c->n = n;
    cudaMallocManaged(&c->x, n * sizeof(float));
    cudaMallocManaged(&c->y, n * sizeof(float));
    cudaMallocManaged(&c->z, n * sizeof(float));
    cudaMallocManaged(&c->vx, n * sizeof(float));
    cudaMallocManaged(&c->vy, n * sizeof(float));
    cudaMallocManaged(&c->vz, n * sizeof(float));
    cudaMallocManaged(&c->ax, n * sizeof(float));
    cudaMallocManaged(&c->ay, n * sizeof(float));
    cudaMallocManaged(&c->az, n * sizeof(float));
    cudaMallocManaged(&c->massa, n * sizeof(float));
}

void corpos_liberar_gpu(Corpos *c){
    cudaFree(c->x);  cudaFree(c->y);  cudaFree(c->z);
    cudaFree(c->vx); cudaFree(c->vy); cudaFree(c->vz);
    cudaFree(c->ax); cudaFree(c->ay); cudaFree(c->az);
    cudaFree(c->massa);
}

int main(int argc, char **argv)
{
    if(argc < 3){
        printf("Uso: %s <corpos> <passos> [bloco=256] [modo=1] [q=1]\n", argv[0]);
        printf("     modo: 0 = simples, 1 = memoria compartilhada, 2 = compartilhada com q threads por corpo\n");
        return 1;
    }

    int n = atoi(argv[1]);
    int passos = atoi(argv[2]);

    int bloco = 256;                          /* valor padrão */
    if(argc >= 4) bloco = atoi(argv[3]);
    int grade = (n + bloco - 1) / bloco;      /* depende do bloco, então vem depois */

    int modo = 1;                             /* 0 = simples, 1 = tile, 2 = tile com q segmentos */
    if(argc >= 5) modo = atoi(argv[4]);
    int q = 1;
    if(argc >= 6) q = atoi(argv[5]);
    if(bloco * q > 1024){
        printf("Erro: bloco x q passa de 1024 threads\n");
        return 1;
    }
    size_t bytes_caixa   = 4 * bloco * sizeof(float);
    size_t bytes_caixa_q = 4 * bloco * q * sizeof(float);

    Corpos c;
    corpos_alocar_gpu(&c, n);
    corpos_inicializar(&c);

    double e0 = energia_cinetica(&c) + energia_potencial_gpu(c, grade, bloco);

    double t0 = tempo_atual();
    for(int p = 0; p < passos; p++){
        if(modo == 0)
            calcular_forcas<<<grade, bloco>>>(c);
        else if(modo == 1)
            calcular_forcas_tile<<<grade, bloco, bytes_caixa>>>(c);
        else
            calcular_forcas_tile_q<<<grade, dim3(bloco, q), bytes_caixa_q>>>(c);
        mover_corpos<<<grade, bloco>>>(c);
    }
    cudaDeviceSynchronize();                  /* espera a GPU terminar */
    double t1 = tempo_atual();

    cudaError_t erro = cudaGetLastError();
    if(erro != cudaSuccess){
        printf("Erro CUDA: %s\n", cudaGetErrorString(erro));
        return 1;
    }

    double e1 = energia_cinetica(&c) + energia_potencial_gpu(c, grade, bloco);

    char nome[32];
    if(modo == 0)      sprintf(nome, "cuda");
    else if(modo == 1) sprintf(nome, "cuda_tile");
    else               sprintf(nome, "cuda_tile_q%d", q);
    relatorio(nome, n, passos, bloco, t1 - t0, e0, e1, soma_verificacao(&c));

    corpos_liberar_gpu(&c);
    return 0;
}
