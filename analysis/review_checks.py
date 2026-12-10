import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
R = ICARE + "/results"; B = 2000
ex = pd.read_csv(f"{R}/oof_example.csv", dtype={"patient": str}); ex["patient"] = ex.patient.str.zfill(4)
X = np.load(f"{R}/features_example.npz")["X"][:, :8]          # age, female, male, other, rosc, ohca, shockable, ttm
y = ex.outcome.astype(int).values; folds = ex.fold.values
def cv(model_fn, cols):
    p = np.full(len(y), np.nan)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        imp = SimpleImputer().fit(X[tr][:, cols]); sc = StandardScaler().fit(imp.transform(X[tr][:, cols]))
        m = model_fn().fit(sc.transform(imp.transform(X[tr][:, cols])), y[tr])
        p[te] = m.predict_proba(sc.transform(imp.transform(X[te][:, cols])))[:, 1]
    return p
rf = lambda: RandomForestClassifier(n_estimators=123, max_leaf_nodes=456, random_state=789, n_jobs=-1)
lr = lambda: LogisticRegression(max_iter=1000)
allc, noro = list(range(8)), [0, 1, 2, 3, 5, 6, 7]
ex["prob_lr"] = cv(lr, allc); ex["prob_rf_norosc"] = cv(rf, noro); ex["prob_lr_norosc"] = cv(lr, noro)
d = pd.read_csv(f"{R}/oof_all_48h.csv", dtype={"patient": str}); d["patient"] = d.patient.str.zfill(4)
d = d.merge(ex[["patient", "prob_lr", "prob_rf_norosc", "prob_lr_norosc"]], on="patient")
M = {"IA": "prob_beegees", "RF clinico": "prob_clin", "LR clinica": "prob_lr", "RF sem RCE": "prob_rf_norosc", "LR sem RCE": "prob_lr_norosc"}
def boot(g, f, seed=42):
    yy = g.outcome.values; r = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = r.integers(0, len(g), len(g))
        if yy[i].min() != yy[i].max(): v.append(f(g.iloc[i]))
    return np.array(v)
auc = lambda c: (lambda g: roc_auc_score(g.outcome, g[c]))
print("=" * 80); print("AUROC (IC95%) - coorte 48-72h"); print("=" * 80)
for s, g in [("Todos", d), ("Mulheres", d[d.sex == "Female"]), ("Homens", d[d.sex == "Male"])]:
    print(f"\n{s} (n={len(g)}, bom/ruim={int((g.outcome==0).sum())}/{int((g.outcome==1).sum())})")
    for n, c in M.items():
        lo, hi = np.percentile(boot(g, auc(c)), [2.5, 97.5]); print(f"  {n:11s} {auc(c)(g):.3f} ({lo:.3f}-{hi:.3f})")
print("\n" + "=" * 80); print("INTERACAO POR SEXO: (IA - comparador) mulheres - (IA - comparador) homens"); print("=" * 80)
f_, m_ = d[d.sex == "Female"], d[d.sex == "Male"]
for n, c in list(M.items())[1:]:
    dif = lambda g: roc_auc_score(g.outcome, g.prob_beegees) - roc_auc_score(g.outcome, g[c])
    vf, vm = boot(f_, dif, 1), boot(m_, dif, 2); k = min(len(vf), len(vm)); v = vf[:k] - vm[:k]
    lo, hi = np.percentile(v, [2.5, 97.5]); p = min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))
    print(f"  vs {n:11s}: mulheres {dif(f_):+.3f} | homens {dif(m_):+.3f} | interacao {dif(f_)-dif(m_):+.3f} ({lo:+.3f} a {hi:+.3f}) p={p:.3f}")
print("\n" + "=" * 80); print("FALTANTES POR SEXO (% sem dado) - coorte 48-72h"); print("=" * 80)
print(d[d.sex.isin(["Female", "Male"])].groupby("sex")[["age", "rosc", "ohca", "shockable", "ttm"]].apply(lambda g: (100 * g.isna().mean()).round(1)).to_string())
print("\nTempo ate RCE faltante por sexo e desfecho (%):")
print(d[d.sex.isin(["Female", "Male"])].groupby(["sex", "outcome"]).rosc.apply(lambda s: round(100 * s.isna().mean(), 1)).to_string())
print("\n" + "=" * 80); print("AUROC da IA por hospital (IC95%)"); print("=" * 80)
for h, g in d.groupby("hospital"):
    lo, hi = np.percentile(boot(g, auc("prob_beegees")), [2.5, 97.5])
    print(f"  {h}: n={len(g)} (bom/ruim {int((g.outcome==0).sum())}/{int((g.outcome==1).sum())}) AUROC {auc('prob_beegees')(g):.3f} ({lo:.3f}-{hi:.3f})")
