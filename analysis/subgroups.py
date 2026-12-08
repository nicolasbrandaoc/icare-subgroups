import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
src = sys.argv[1] if len(sys.argv) > 1 else ICARE + "/results/oof_example.csv"
col = sys.argv[2] if len(sys.argv) > 2 else "prob_cv"
df = pd.read_csv(src); rng = np.random.default_rng(42)

def tpr95(y, p):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= 0.05].max()
def ci(y, p, f, B=2000):
    v = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): v.append(f(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])

def idade(a):
    if pd.isna(a): return None
    return "<50" if a < 50 else "50-64" if a < 65 else ">=65"
df["Idade"] = df.age.apply(idade)
lab = {"shockable": {True: "Chocável", False: "Não chocável"},
       "ohca": {True: "Extra-hospitalar", False: "Intra-hospitalar"},
       "ttm": {33.0: "TTM 33", 36.0: "TTM 36"}}
grupos = [("Geral", df)]
for var, nome in [("sex", "Sexo"), ("Idade", "Idade"), ("shockable", "Ritmo"),
                  ("ohca", "Local"), ("ttm", "TTM"), ("hospital", "Hospital")]:
    for v, g in df.groupby(var):
        grupos.append((f"{nome}: {lab.get(var, {}).get(v, v)}", g))

rows = []
for nome, g in grupos:
    y, p = g.outcome.values, g[col].values
    if y.min() == y.max(): continue
    a, (al, ah) = roc_auc_score(y, p), ci(y, p, roc_auc_score)
    t, (tl, th) = tpr95(y, p), ci(y, p, tpr95)
    rows.append(dict(grupo=nome, n=len(g), poor=int(y.sum()), auroc=a, auroc_l=al, auroc_h=ah,
                     sens_esp95=t, sens_l=tl, sens_h=th))
r = pd.DataFrame(rows)
base = src.replace(".csv", f"_{col}")
r.to_csv(base + "_subgrupos.csv", index=False)
pd.set_option("display.width", 200)
print(r.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 0.35 * len(r) + 1))
yy = np.arange(len(r))[::-1]
ax.errorbar(r.auroc, yy, xerr=[r.auroc - r.auroc_l, r.auroc_h - r.auroc], fmt="o", capsize=3)
ax.axvline(0.5, ls="--", c="gray"); ax.axvline(r.auroc[0], ls=":", c="red")
ax.set_yticks(yy); ax.set_yticklabels([f"{g} (n={n})" for g, n in zip(r.grupo, r.n)])
ax.set_xlabel("AUROC (IC 95%)"); ax.set_xlim(0, 1); plt.tight_layout()
plt.savefig(base + "_forest.png", dpi=200); print("Figura:", base + "_forest.png")
