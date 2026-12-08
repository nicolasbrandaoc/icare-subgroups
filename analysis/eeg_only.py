import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
R = ICARE + "/results"; B = 2000
e = pd.read_csv(f"{R}/oof_beegees_eeg.csv", dtype={"patient": str}); e["patient"] = e.patient.str.zfill(4)
def sens95(y, p):
    f, t, _ = roc_curve(y, p); return 100 * t[f <= 0.05].max()
def ci(v): return np.percentile(v, [2.5, 97.5])
for nome, arq in [("48-72h (n=246)", "oof_all_48h.csv"), ("todos (n=341)", "oof_all.csv")]:
    d = pd.read_csv(f"{R}/{arq}", dtype={"patient": str}); d["patient"] = d.patient.str.zfill(4)
    d = d.merge(e[["patient", "prob_beegees_eeg"]], on="patient", how="left")
    print("=" * 70); print(nome, "| sem predicao EEG:", d.prob_beegees_eeg.isna().sum()); d = d.dropna(subset=["prob_beegees_eeg"])
    y = d.outcome.values; rng = np.random.default_rng(42)
    M = {"clin": "prob_clin", "ia": "prob_beegees", "eeg": "prob_beegees_eeg"}
    bs = {k: [] for k in ["eeg", "s95", "eeg-clin", "eeg-ia"]}
    for _ in range(B):
        i = rng.integers(0, len(d), len(d)); yi = y[i]
        if yi.min() == yi.max(): continue
        a = {k: roc_auc_score(yi, d[c].values[i]) for k, c in M.items()}
        bs["eeg"].append(a["eeg"]); bs["s95"].append(sens95(yi, d.prob_beegees_eeg.values[i]))
        bs["eeg-clin"].append(a["eeg"] - a["clin"]); bs["eeg-ia"].append(a["eeg"] - a["ia"])
    a = {k: roc_auc_score(y, d[c]) for k, c in M.items()}
    print(f"AUROC so-EEG {a['eeg']:.3f} ({ci(bs['eeg'])[0]:.3f}-{ci(bs['eeg'])[1]:.3f}) | IA completa {a['ia']:.3f} | clinico {a['clin']:.3f}")
    print(f"Sens@esp95 so-EEG {sens95(y, d.prob_beegees_eeg):.1f} ({ci(bs['s95'])[0]:.1f}-{ci(bs['s95'])[1]:.1f})")
    print(f"Dif so-EEG - clinico {a['eeg']-a['clin']:+.3f} ({ci(bs['eeg-clin'])[0]:+.3f} a {ci(bs['eeg-clin'])[1]:+.3f})")
    print(f"Dif so-EEG - IA completa {a['eeg']-a['ia']:+.3f} ({ci(bs['eeg-ia'])[0]:+.3f} a {ci(bs['eeg-ia'])[1]:+.3f})")
    for s, g in d[d.sex.isin(["Female", "Male"])].groupby("sex"):
        yy = g.outcome.values; r = np.random.default_rng(42); v = []
        for _ in range(B):
            i = r.integers(0, len(g), len(g))
            if yy[i].min() == yy[i].max(): continue
            v.append(roc_auc_score(yy[i], g.prob_beegees_eeg.values[i]) - roc_auc_score(yy[i], g.prob_clin.values[i]))
        ae = roc_auc_score(yy, g.prob_beegees_eeg); ac = roc_auc_score(yy, g.prob_clin)
        print(f"  {s:6s} n={len(g)}: so-EEG {ae:.3f} | clinico {ac:.3f} | dif {ae-ac:+.3f} ({ci(v)[0]:+.3f} a {ci(v)[1]:+.3f})")
