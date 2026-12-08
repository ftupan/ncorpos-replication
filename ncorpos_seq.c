/* ncorpos_seq.c — versão sequencial da simulação de N corpos (referência).
 * A cada passo, calcular_forcas soma a gravidade de todos os pares, O(N²),
 * e mover_corpos atualiza velocidade e posição (Euler semi-implícito).
 * A energia total antes e depois e a soma de verificação servem para
 * validar as versões paralelas.
 * Uso: ./ncorpos_seq <corpos> <passos>
 */

#include<time.h>
#include "ncorpos_comum.h"



double tempo_atual(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void calcular_forcas(Corpos *c){
    int n = c->n;
    for(int i = 0; i < n; i++){
        float xi = c->x[i], yi = c->y[i], zi = c->z[i];
        float axi = 0.0f, ayi = 0.0f, azi = 0.0f;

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
    
    double t0 = tempo_atual();
    for(int p = 0; p < passos; p++){
        calcular_forcas(&c);
        mover_corpos(&c);
    }


    
    double t1 = tempo_atual();
    double e1 = energia_cinetica(&c) + energia_potencial(&c);

    relatorio("seq", n, passos, 1, t1 - t0, e0, e1, soma_verificacao(&c));
    
    corpos_liberar(&c);


    
    return 0;
}
