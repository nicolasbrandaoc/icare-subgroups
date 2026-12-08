import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
R = ICARE + "/results"
df = pd.read_csv(f"{R}/oof_all_48h.csv", dtype={"patient": str}).reset_index(drop=True)
rng = np.random.default_rng(42); col = "prob_beegees"
def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3); return np.log(p / (1 - p)).reshape(-1, 1)
def slope(y, p): return LogisticRegression(C=1e6).fit(logit(p), y).coef_[0][0]
def recal(d):
    y, p = d.outcome.values, d[col].values; out = np.full(len(d), np.nan)
    k = int(min(5, np.bincount(y).min()))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=42).split(p, y):
        m = LogisticRegression(C=1e6).fit(logit(p[tr]), y[tr]); out[te] = m.predict_proba(logit(p[te]))[:, 1]
    return out
df["p_local"] = np.nan
for h, g in df.groupby("hospital"): df.loc[g.index, "p_local"] = recal(g)
df["p_global"] = recal(df)

print("=" * 92); print("1) CALIBRACAO DA IA POR HOSPITAL (48-72h)"); print("=" * 92)
rows = []
for h, g in df.groupby("hospital"):
    y, p = g.outcome.values, g[col].values
    bs = [y[i].mean() - p[i].mean() for i in (rng.integers(0, len(g), len(g)) for _ in range(1000))]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(hospital=h, n=len(g), previsto=100*p.mean(), observado=100*y.mean(),
                     dif_pp=100*(y.mean()-p.mean()), ic=f"{100*lo:+.0f} a {100*hi:+.0f}",
                     inclinacao=slope(y, p), auroc=roc_auc_score(y, p)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("(dif_pp > 0: IA subestima o risco; < 0: superestima)")

print("\n" + "=" * 92); print("2) RECALIBRACAO: original x unica para todos x local por hospital"); print("=" * 92)
rows = []
for h, g in list(df.groupby("hospital")) + [("TODOS", df)]:
    y = g.outcome.values; r = {"hospital": h, "n": len(g)}
    for nome, c in [("orig", col), ("global", "p_global"), ("local", "p_local")]:
        p = g[c].values
        r[f"Brier_{nome}"] = brier_score_loss(y, p)
        r[f"dif_{nome}"] = 100 * (y.mean() - p.mean())
        r[f"AUROC_{nome}"] = roc_auc_score(y, p)
    rows.append(r)
t = pd.DataFrame(rows)
print(t[["hospital", "n", "Brier_orig", "Brier_global", "Brier_local"]].round(3).to_string(index=False))
print("\nDiferenca observado - previsto (p.p.):")
print(t[["hospital", "dif_orig", "dif_global", "dif_local"]].round(1).to_string(index=False))
print("\nAUROC (deve mudar pouco):")
print(t[["hospital", "AUROC_orig", "AUROC_global", "AUROC_local"]].round(3).to_string(index=False))
print("\nReferencia: Brier de chutar a prevalencia em cada hospital:")
print(df.groupby("hospital").outcome.apply(lambda y: y.mean()*(1-y.mean())).round(3).to_dict())

fig, ax = plt.subplots(figsize=(6.5, 4.5))
hs = sorted(df.hospital.unique()); x = np.arange(len(hs))
obs = [df[df.hospital == h].outcome.mean() for h in hs]
for c, lbl, mk in [(col, "IA original", "o"), ("p_global", "Recalib. unica", "s"), ("p_local", "Recalib. local", "^")]:
    ax.scatter(x, [df[df.hospital == h][c].mean() for h in hs], marker=mk, s=60, label=lbl)
ax.scatter(x, obs, marker="_", s=600, c="black", label="Observado")
ax.set_xticks(x); ax.set_xticklabels([f"Hosp. {h}" for h in hs]); ax.set_ylim(0, 1)
ax.set_ylabel("Risco medio de desfecho ruim"); ax.legend(fontsize=8); plt.tight_layout()
plt.savefig(f"{R}/calibracao_hospital.png", dpi=200); print(f"\nFigura: {R}/calibracao_hospital.png")
