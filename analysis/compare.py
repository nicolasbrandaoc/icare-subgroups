import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = ICARE + "/results"
v = pd.read_csv(f"{R}/oof_variants.csv", dtype={"patient": str})
b = pd.read_csv(f"{R}/oof_beegees.csv", dtype={"patient": str})[["patient", "prob_beegees"]]
for d in (v, b): d["patient"] = d.patient.str.zfill(4)
df = v.merge(b, on="patient")
assert len(df) == 341 and df.prob_beegees.notna().all(), "merge ou predições incompletas"
df.to_csv(f"{R}/oof_all.csv", index=False)
df[df.last_hour >= 48].to_csv(f"{R}/oof_all_48h.csv", index=False)
rng = np.random.default_rng(42)
modelos = {"BEEGees": "prob_beegees", "Clínico": "prob_clin", "Clín+EEG simples": "prob_all", "EEG simples": "prob_eeg"}
for nome, d in [("TODOS (341)", df), ("48-72h (246)", df[df.last_hour >= 48])]:
    y = d.outcome.values; idx = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
    idx = [i for i in idx if y[i].min() != y[i].max()]
    print(f"\n===== {nome}")
    for m, c in modelos.items():
        p = d[c].values; bs = [roc_auc_score(y[i], p[i]) for i in idx]
        print(f"  {m:17s} AUROC {roc_auc_score(y, p):.3f}  (IC {np.percentile(bs,2.5):.3f}-{np.percentile(bs,97.5):.3f})")
    pb, pc = d.prob_beegees.values, d.prob_clin.values
    dif = [roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pc[i]) for i in idx]
    print(f"  Diferença BEEGees - Clínico: {roc_auc_score(y,pb)-roc_auc_score(y,pc):+.3f}  (IC {np.percentile(dif,2.5):+.3f} a {np.percentile(dif,97.5):+.3f})")
