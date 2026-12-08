import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, brier_score_loss
from sklearn.linear_model import LogisticRegression
R = ICARE + "/results"
df = pd.read_csv(f"{R}/oof_all_48h.csv", dtype={"patient": str})
df = df[df.sex.isin(["Female", "Male"])]
rng = np.random.default_rng(42)
mods = {"IA (BEEGees)": "prob_beegees", "Clinico": "prob_clin"}
lab = {"Female": "Mulheres", "Male": "Homens"}

def slope(y, p):
    p = np.clip(p, 1e-3, 1 - 1e-3); x = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1e6).fit(x, y).coef_[0][0]

print("=" * 78); print("TAXAS DE ERRO POR SEXO (48-72h)"); print("=" * 78)
for nome, col in mods.items():
    fpr, tpr, thr = roc_curve(df.outcome, df[col]); t95 = thr[fpr <= 0.05].min()
    for t, rot in [(0.5, "limiar 0,5"), (t95, f"limiar esp.95% ({t95:.2f})")]:
        print(f"\n{nome} | {rot}")
        for s, g in df.groupby("sex"):
            good, poor = g[g.outcome == 0], g[g.outcome == 1]
            fp, tp = (good[col] >= t).sum(), (poor[col] >= t).sum()
            print(f"  {lab[s]:8s}: bons rotulados ruins {fp:2d}/{len(good):2d} ({100*fp/len(good):3.0f}%) | "
                  f"ruins detectados {tp:2d}/{len(poor):2d} ({100*tp/len(poor):3.0f}%)")

print("\n" + "=" * 78); print("CALIBRACAO POR SEXO"); print("=" * 78)
print("(risco previsto x observado; inclinacao ideal = 1; Brier menor = melhor)")
for nome, col in mods.items():
    print(f"\n{nome}")
    for s, g in df.groupby("sex"):
        y, p = g.outcome.values, g[col].values
        bs = []
        for _ in range(1000):
            i = rng.integers(0, len(g), len(g))
            if y[i].min() != y[i].max(): bs.append(y[i].mean() - p[i].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {lab[s]:8s}: previsto {100*p.mean():4.0f}% | observado {100*y.mean():4.0f}% | "
              f"dif {100*(y.mean()-p.mean()):+4.0f} p.p. (IC {100*lo:+.0f} a {100*hi:+.0f}) | "
              f"inclinacao {slope(y, p):.2f} | Brier {brier_score_loss(y, p):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, (nome, col) in zip(axes, mods.items()):
    for s, g in df.groupby("sex"):
        q = pd.qcut(g[col].rank(method="first"), 4, labels=False)
        c = g.groupby(q).agg(pr=(col, "mean"), ob=("outcome", "mean"))
        ax.plot(c.pr, c.ob, "o-", label=f"{lab[s]} (n={len(g)})")
    ax.plot([0, 1], [0, 1], "--", c="gray", lw=1)
    ax.set_title(nome); ax.set_xlabel("Risco previsto de desfecho ruim"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("Proporcao observada de desfecho ruim"); axes[1].legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{R}/calibracao_sexo.png", dpi=200)
print(f"\nFigura: {R}/calibracao_sexo.png")
