/* ncorpos_omp.c — versão OpenMP da simulação de N corpos.
 * Uma região paralela envolve o laço do tempo; as forças são divididas
 * com "omp for schedule(runtime)" e o laço interno é vetorizado com
 * "omp simd reduction". A energia potencial usa "reduction(+:ep)".
 * Uso: OMP_NUM_THREADS=8 OMP_SCHEDULE=dynamic,64 ./ncorpos_omp <corpos> <passos>
 */

#include<omp.h>
#include "ncorpos_comum.h"



void calcular_forcas(Corpos *c){
    int n = c->n;
    #pragma omp for schedule(runtime)
    for(int i = 0; i < n; i++){
        float xi = c->x[i], yi = c->y[i], zi = c->z[i];
        float axi = 0.0f, ayi = 0.0f, azi = 0.0f;

        #pragma omp simd reduction(+:axi,ayi,azi)
        for(int j = 0; j < n; j++){
            float dx = c->x[j] - xi;
            float dy = c->y[j] - yi;
            float dz = c->z[j] - zi;
            float dist2 = dx * dx + dy * dy + dz * dz + EPS2;
            float inv = 1.0f / sqrtf(dist2);
            float inv3 = inv * inv * inv;
            float s = c->massa[j] * inv3;
            axi += dx * s;
            ayi += dy * s;
            azi += dz * s;
        }
        c->ax[i] = axi;  c->ay[i] = ayi;  c->az[i] = azi;
    }
}

void mover_corpos(Corpos *c){
    #pragma omp for schedule(static)
    for(int i = 0; i < c->n; i++){
        c->vx[i]+= c->ax[i] * DT;
        c->vy[i]+= c->ay[i] * DT;
        c->vz[i]+= c->az[i] * DT;
        c->x[i]+= c->vx[i] * DT;
        c->y[i]+= c->vy[i] * DT;
        c->z[i] += c->vz[i] * DT;
    }
}


double energia_potencial(Corpos *c){
    double ep = 0.0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:ep)
    for(int i = 0; i < c->n; i++)
        for(int j = i + 1; j < c->n; j++){
            double dx = c->x[j] - c->x[i];
            double dy = c->y[j] - c->y[i];
            double dz = c->z[j] - c->z[i];
            ep -= (double) c->massa[i] * c->massa[j]
                  / sqrt(dx * dx + dy * dy + dz * dz + EPS2);
        }
    return ep;
}


int main(int argc, char **argv)
{
    if(argc !=3){
        printf("Uso: %s <corpos> <passos> \n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int passos = atoi(argv[2]);



    Corpos c;
    corpos_alocar(&c, n);


    corpos_inicializar(&c);

    

    double e0 = energia_cinetica(&c) + energia_potencial(&c);
    
    double t0 = omp_get_wtime();
    
    #pragma omp parallel
    for(int p = 0; p < passos; p++){
        calcular_forcas(&c);
        mover_corpos(&c);
    }


    
    double t1 = omp_get_wtime();
    double e1 = energia_cinetica(&c) + energia_potencial(&c);

    relatorio("omp", n, passos, omp_get_max_threads(), t1 - t0, e0, e1, soma_verificacao(&c));
    
    corpos_liberar(&c);


    
    return 0;
}
