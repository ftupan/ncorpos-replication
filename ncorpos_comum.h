/* ncorpos_comum.h — código compartilhado pelas três versões (seq, omp, cuda).
 * Define a struct Corpos no formato SoA (uma lista para cada grandeza:
 * x, y, z, vx, vy, vz, ax, ay, az, massa), as constantes EPS2 e DT,
 * a alocação, o sorteio determinístico dos corpos (semente 42),
 * a energia cinética, a soma de verificação e o relatório (texto + linha CSV).
 */

#ifndef NCORPOS_COMUM_H
#define NCORPOS_COMUM_H

#include<stdio.h>
#include<stdlib.h>
#include<time.h>
#include<math.h>

#define EPS2 0.01f
#define DT 0.001f



typedef struct {
    int n;
    float *x, *y, *z;
    float *vx, *vy, *vz;
    float *ax, *ay, *az;
    float *massa;
} Corpos;


float *nova_lista(int n){
    float *p =(float*) malloc((size_t) n * sizeof(float));
    if(p== NULL){
        printf("Erro: memoria insuficiente \n");
        exit(1);
    }
    return p;
}

void corpos_alocar(Corpos *c, int n){

    c->n  = n;
    c->x  = nova_lista(n);  c->y  =nova_lista(n);  c->z  = nova_lista(n);
    c->vx = nova_lista(n);  c->vy = nova_lista(n);  c->vz = nova_lista(n);
    c->ax = nova_lista(n);  c->ay = nova_lista(n);  c->az = nova_lista(n);
    c->massa = nova_lista(n);
}

void corpos_liberar(Corpos *c){
    free(c->x);  free(c->y);  free(c->z);
    free(c->vx); free(c->vy); free(c->vz);
    free(c->ax); free(c->ay); free(c->az);
    free(c->massa);

}

float sortear(unsigned int *estado){
    *estado = *estado * 1664525u + 1013904223u;
    return (float)(*estado >> 8) / 16777216.0f;
}

void corpos_inicializar(Corpos *c){
    unsigned int estado = 42;

    for(int i = 0; i < c->n; i++){
        float px, py, pz, r2;
        do {
            px = 2.0f * sortear(&estado) - 1.0f;
            py = 2.0f * sortear(&estado) - 1.0f;
            pz = 2.0f * sortear(&estado) - 1.0f;
            r2 = px * px + py * py + pz * pz;
        } while(r2 > 1.0f);

        c->x[i] = px;  c->y[i] = py;  c->z[i] = pz;

        c->vx[i] = -0.5f * py;
        c->vy[i] =  0.5f * px;
        c->vz[i] =  0.0f;

        c->ax[i] = c->ay[i] = c->az[i] = 0.0f;

        c->massa[i] = 1.0f / (float) c->n;
    }
}




double energia_cinetica(Corpos *c){
    double ec = 0.0;
    for(int i = 0; i < c->n; i++){
        double v2 = (double) c->vx[i] * c->vx[i]
                  + (double) c->vy[i] * c->vy[i]
                  + (double) c->vz[i] * c->vz[i];
        ec += 0.5 * c->massa[i] * v2;
    }
    return ec;
}




double soma_verificacao(Corpos *c){
    double s = 0.0;
    for(int i = 0; i < c->n; i++)
        s += fabs((double) c->x[i]) + fabs((double) c->y[i]) + fabs((double) c->z[i]);
    return s;
}


void relatorio(const char *versao, int n, int passos, int threads, double tempo, double e0, double     e1, double soma){
    
    double interacoes = (double) n * n * passos;
    double gflops = interacoes * 20.0 / tempo / 1e9;  
    double erro = fabs((e1 - e0) / e0);

    printf("Versao..............: %s\n", versao);
    printf("Corpos..............: %d\n", n);
    printf("Passos..............: %d\n", passos);
    printf("Threads.............: %d\n", threads);
    printf("Tempo (s)...........: %.4f\n", tempo);
    printf("Interacoes/s........: %.3e\n", interacoes / tempo);
    printf("GFLOPS..............: %.2f\n", gflops);
    printf("Energia inicial.....: %.8f\n", e0);
    printf("Energia final.......: %.8f\n", e1);
    printf("Erro relativo energ.: %.3e\n", erro);
    printf("Soma de verificacao : %.6f\n", soma);
    printf("CSV,%s,%d,%d,%d,%.6f,%.4f,%.3e,%.6f\n",
           versao, n, passos, threads, tempo, gflops, erro, soma);
}

#endif
