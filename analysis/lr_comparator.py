import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
R = ICARE + "/results"; B = 2000
ex = pd.read_csv(f"{R}/oof_example.csv", dtype={"patient": str}); ex["patient"] = ex.patient.str.zfill(4)
X = np.load(f"{R}/features_example.npz")["X"][:, :8]; y = ex.outcome.astype(int).values; folds = ex.fold.values
p = np.full(len(y), np.nan)
for k in np.unique(folds):
    tr, te = folds != k, folds == k
    imp = SimpleImputer().fit(X[tr]); sc = StandardScaler().fit(imp.transform(X[tr]))
    m = LogisticRegression(max_iter=1000).fit(sc.transform(imp.transform(X[tr])), y[tr])
    p[te] = m.predict_proba(sc.transform(imp.transform(X[te])))[:, 1]
ex["prob_lr"] = p; ex[["patient", "prob_lr"]].to_csv(f"{R}/oof_lr.csv", index=False)
def sens95(yy, pp):
    f, t, _ = roc_curve(yy, pp); return 100 * t[f <= 0.05].max()
def boot(g, fn, seed=42):
    yy = g.outcome.values; r = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = r.integers(0, len(g), len(g))
        if yy[i].min() != yy[i].max(): v.append(fn(g.iloc[i]))
    return np.array(v)
ci = lambda v: "(%.3f to %.3f)" % tuple(np.percentile(v, [2.5, 97.5]))
A = lambda c: (lambda g: roc_auc_score(g.outcome, g[c]))
D = lambda a, b: (lambda g: roc_auc_score(g.outcome, g[a]) - roc_auc_score(g.outcome, g[b]))
grp = {"Women": lambda d: d.sex == "Female", "Men": lambda d: d.sex == "Male", "<50": lambda d: d.age < 50,
       "50-64": lambda d: (d.age >= 50) & (d.age < 65), ">=65": lambda d: d.age >= 65, "Non-shockable": lambda d: d.shockable == 0,
       "Shockable": lambda d: d.shockable == 1, "In-hospital": lambda d: d.ohca == 0, "Out-of-hospital": lambda d: d.ohca == 1,
       "33C": lambda d: d.ttm == 33, "36C": lambda d: d.ttm == 36, **{f"Hosp {h}": (lambda h: lambda d: d.hospital == h)(h) for h in "ABDEF"}}
for nome, arq in [("PRIMARY 48-72h", "oof_all_48h.csv"), ("ALL 341", "oof_all.csv")]:
    d = pd.read_csv(f"{R}/{arq}", dtype={"patient": str}); d["patient"] = d.patient.str.zfill(4)
    d = d.merge(ex[["patient", "prob_lr"]], on="patient")
    print("=" * 90); print(nome, "n =", len(d)); print("=" * 90)
    for n, c in [("AI", "prob_beegees"), ("LR", "prob_lr"), ("RF", "prob_clin")]:
        print(f"  {n}: AUROC {A(c)(d):.3f} {ci(boot(d, A(c)))} | sens@spec95 {sens95(d.outcome, d[c]):.1f} {ci(boot(d, lambda g: sens95(g.outcome, g[c])))} | Brier {brier_score_loss(d.outcome, d[c]):.3f}")
    print(f"  AI - LR: {D('prob_beegees','prob_lr')(d):+.3f} {ci(boot(d, D('prob_beegees','prob_lr')))}")
    print(f"  LR - RF: {D('prob_lr','prob_clin')(d):+.3f} {ci(boot(d, D('prob_lr','prob_clin')))}")
    print("  --- subgroups: n good/poor | LR AUROC | AI-LR (95%CI)")
    for k, f in grp.items():
        g = d[f(d)]
        print(f"  {k:15s} {len(g):3d} {int((g.outcome==0).sum())}/{int((g.outcome==1).sum())} | LR {A('prob_lr')(g):.3f} | AI-LR {D('prob_beegees','prob_lr')(g):+.3f} {ci(boot(g, D('prob_beegees','prob_lr')))}")
    f_, m_ = d[d.sex == "Female"], d[d.sex == "Male"]
    vf, vm = boot(f_, D('prob_beegees','prob_lr'), 1), boot(m_, D('prob_beegees','prob_lr'), 2); k = min(len(vf), len(vm)); v = vf[:k] - vm[:k]
    pv = min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))
    print(f"  Interaction sex (AI-LR): {D('prob_beegees','prob_lr')(f_) - D('prob_beegees','prob_lr')(m_):+.3f} {ci(v)} p={pv:.3f}")
d = pd.read_csv(f"{R}/oof_all_48h.csv", dtype={"patient": str}); d["patient"] = d.patient.str.zfill(4); d = d.merge(ex[["patient", "prob_lr"]], on="patient")
fpr, tpr, thr = roc_curve(d.outcome, d.prob_lr); t95 = thr[fpr <= 0.05].min()
print("=" * 90); print(f"LR errors by sex (primary) | threshold 0.5 and spec95 ({t95:.2f})"); print("=" * 90)
for t in [0.5, t95]:
    for s, g in d[d.sex.isin(["Female", "Male"])].groupby("sex"):
        gd, pr = g[g.outcome == 0], g[g.outcome == 1]
        print(f"  t={t:.2f} {s:6s}: FP {(gd.prob_lr>=t).sum()}/{len(gd)} | TP {(pr.prob_lr>=t).sum()}/{len(pr)}")
lg = lambda q: np.log(np.clip(q, 1e-3, 1 - 1e-3) / (1 - np.clip(q, 1e-3, 1 - 1e-3))).reshape(-1, 1)
for s, g in d[d.sex.isin(["Female", "Male"])].groupby("sex"):
    sl = LogisticRegression(C=1e6).fit(lg(g.prob_lr.values), g.outcome).coef_[0][0]
    print(f"  LR calibration {s}: predicted {100*g.prob_lr.mean():.0f}% observed {100*g.outcome.mean():.0f}% slope {sl:.2f} Brier {brier_score_loss(g.outcome, g.prob_lr):.3f}")
