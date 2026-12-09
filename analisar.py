#!/usr/bin/env python3
"""analisar.py — gera as figuras e tabelas do artigo a partir de replicacao.csv.

uso: python3 analisar.py replicacao.csv <pasta_do_artigo>
Saída: <pasta>/figures/*.pdf e <pasta>/results.tex (macros e tabelas em LaTeX).
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

arq = sys.argv[1] if len(sys.argv) > 1 else "replicacao.csv"
saida = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(os.path.join(saida, "figures"), exist_ok=True)

d = pd.read_csv(arq)
med = (d.groupby(["experimento", "versao", "n", "bloco"])
         .agg(gflops=("gflops", "median"), tempo=("tempo", "median"),
              soma=("soma", "first"), erro=("erro", "median"), reps=("gflops", "size"))
         .reset_index())

AZ, LA, CI, ES = "#1f5fa8", "#e07a1f", "#8a8590", "#123f73"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "figure.dpi": 150})

def salva(fig, nome):
    fig.tight_layout()
    fig.savefig(os.path.join(saida, "figures", nome))
    plt.close(fig)

tex = []
def macro(nome, valor):
    tex.append(f"\\newcommand{{\\{nome}}}{{{valor}}}")

# ---------- Figura 1: GFLOPS x N (melhor p), tile e simples (R1, R3) ----------
e1 = med[med.experimento.str.startswith("E1")]
tile = e1[e1.experimento == "E1_tile"]
melhor = tile.loc[tile.groupby("n").gflops.idxmax()].sort_values("n")
simp = e1[e1.experimento == "E1_simples"].sort_values("n")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.plot(melhor.n, melhor.gflops, "-o", color=AZ, ms=4, label="Tiled (best $p$)")
ax.plot(simp.n, simp.gflops, "-s", color=LA, ms=4, label="Naive (no shared memory)")
ax.axhline(200, color=CI, ls="--", lw=1)
ax.text(melhor.n.min(), 260, "Nyland et al. (8800 GTX): ~200", color="#555", fontsize=7)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("Number of bodies $N$"); ax.set_ylabel("GFLOP/s (20 flops/interaction)")
ax.legend(frameon=False, fontsize=8)
salva(fig, "fig_gflops_vs_n.pdf")

linhas = []
for _, r in melhor.iterrows():
    s = simp[simp.n == r.n]
    gs = s.gflops.iloc[0] if len(s) else float("nan")
    linhas.append(f"{int(r.n):,} & {int(r.bloco)} & {r.gflops:,.0f} & {gs:,.0f} & {r.gflops/gs:.2f} \\\\".replace(",", "{,}"))
tex.append("\\newcommand{\\TabelaN}{%\n" + "\n".join(linhas) + "}")
r16 = melhor[melhor.n == 16384]
if len(r16):
    macro("GflopsDezesseisK", f"{r16.gflops.iloc[0]:,.0f}".replace(",", "{,}"))
    macro("InteracoesDezesseisK", f"{r16.gflops.iloc[0]/20:,.0f}".replace(",", "{,}"))
macro("GflopsMax", f"{melhor.gflops.max():,.0f}".replace(",", "{,}"))
macro("NGflopsMax", f"{int(melhor.loc[melhor.gflops.idxmax(), 'n']):,}".replace(",", "{,}"))

# ---------- Figura 2: tamanho do tile p (R4) ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0))
cores = [LA, AZ, ES, CI]
for cor, n in zip(cores + ["#5b8fd6"], [1024, 4096, 16384, 65536, 262144]):
    x = tile[tile.n == n].sort_values("bloco")
    if len(x):
        ax.plot(x.bloco, x.gflops / x.gflops.max(), "-o", color=cor, ms=4, label=f"$N$ = {n:,}")
ax.set_xscale("log", base=2); ax.set_xticks([32, 64, 128, 256, 512]); ax.set_xticklabels(["32", "64", "128", "256", "512"])
ax.set_xlabel("Tile size $p$ (threads per block)"); ax.set_ylabel("GFLOP/s relative to the best $p$")
ax.legend(frameon=False, fontsize=7, loc="lower center", ncol=2)
salva(fig, "fig_tile_size.pdf")

# ---------- Figura 3: desenrolamento (R2) ----------
e2 = med[med.experimento.str.startswith("E2")].copy()
e2["u"] = e2.experimento.str.extract(r"u(\d+)").astype(int)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for cor, n in zip([LA, AZ], sorted(e2.n.unique())):
    x = e2[e2.n == n].sort_values("u")
    base = x[x.u == 1].gflops.iloc[0]
    ax.plot(x.u, x.gflops / base, "-o", color=cor, ms=4, label=f"$N$ = {n:,}")
    for _, r in x.iterrows():
        macro(f"Unroll{'ABCDEFGH'[int(r.u).bit_length()-1]}N{'Small' if n == 16384 else 'Large'}", f"{r.gflops/base:.2f}")
ax.axhline(1, color=CI, lw=1)
ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
ax.set_xlabel("Unroll factor"); ax.set_ylabel("Speedup over no unrolling")
ax.legend(frameon=False, fontsize=8)
salva(fig, "fig_unroll.pdf")

# ---------- Figura 4: q threads por corpo (R5) ----------
e3 = med[med.experimento.str.startswith("E3")].copy()
e3["q"] = e3.experimento.str.extract(r"_q(\d+)").astype(int)
e3["p"] = e3.experimento.str.extract(r"_p(\d+)").astype(int)
fig, ax = plt.subplots(figsize=(4.6, 3.0))
linhas = []
for cor, n in zip([LA, AZ, ES, CI, "#5b8fd6"], sorted(e3.n.unique())):
    # para cada q, o melhor p; ganho relativo a q = 1 com o melhor p
    x = e3[e3.n == n].groupby("q").gflops.max().sort_index()
    ax.plot(x.index, x / x.loc[1], "-o", color=cor, ms=4, label=f"$N$ = {n:,}")
    linhas.append(f"{n:,} & " + " & ".join(f"{x.loc[q]/x.loc[1]:.2f}" for q in [1, 2, 4, 8]) + " \\\\")
ax.axhline(1, color=CI, lw=1)
ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"])
ax.set_xlabel("Threads per body $q$"); ax.set_ylabel("Speedup over $q = 1$")
ax.legend(frameon=False, fontsize=8)
salva(fig, "fig_threads_per_body.pdf")
tex.append("\\newcommand{\\TabelaQ}{%\n" + "\n".join(linhas).replace(",", "{,}") + "}")

# ---------- Tabela: rsqrtf (E4) ----------
e4 = med[med.experimento.str.startswith("E4")]
linhas = []
for n in sorted(e4.n.unique()):
    a = e4[(e4.n == n) & (e4.experimento == "E4_sqrt")].gflops.iloc[0]
    b = e4[(e4.n == n) & (e4.experimento == "E4_rsqrt")].gflops.iloc[0]
    linhas.append(f"{n:,} & {a:,.0f} & {b:,.0f} & {b/a:.2f} \\\\".replace(",", "{,}"))
tex.append("\\newcommand{\\TabelaRsqrt}{%\n" + "\n".join(linhas) + "}")

# ---------- Tabela: CPU x GPU (E5) ----------
e5 = med[med.experimento.str.startswith("E5")]
if len(e5):
    linhas = []
    for n in sorted(e5.n.unique()):
        g = lambda e: e5[(e5.n == n) & (e5.experimento == e)].gflops
        gpu = g("E5_gpu").iloc[0]
        def lin(rotulo, e):
            v = g(e)
            if len(v):
                sp = gpu / v.iloc[0]
                spf = f"{sp:.1f}" if sp < 10 else f"{sp:,.0f}"
                linhas.append(f"{n:,} & {rotulo} & {v.iloc[0]:,.1f} & {spf} \\\\".replace(",", "{,}").replace("OpenMP{,}", "OpenMP,"))
        lin("Serial C (no SIMD)", "E5_seq")
        lin("OpenMP, 1 thread + SIMD", "E5_omp_t1")
        lin("OpenMP, 28 threads + SIMD", "E5_omp_t28")
        lin("OpenMP, 56 threads + SIMD", "E5_omp_t56")
    tex.append("\\newcommand{\\TabelaCPU}{%\n" + "\n".join(linhas) + "}")

# ---------- verificação: soma idêntica entre variantes para o mesmo N e passos ----------
chk = d.groupby(["n", "passos"]).soma.agg(["min", "max"])
chk["dif_rel"] = (chk["max"] - chk["min"]) / chk["max"].abs()
macro("MaxDifRelSoma", f"{chk.dif_rel.max():.1e}")
macro("ErroEnergiaMax", f"{d.erro.max():.1e}")
macro("NumExecucoes", f"{len(d)}")

with open(os.path.join(saida, "results.tex"), "w") as f:
    f.write("% gerado por analisar.py — não editar à mão\n" + "\n".join(tex) + "\n")
print(f"OK: {len(d)} execuções, figuras em {saida}/figures, macros em {saida}/results.tex")
print(chk.to_string())
