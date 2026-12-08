import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.expanduser("~/icare/code/python-example-2023"))
from helper_code import *
from team_code import get_features
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = os.path.expanduser("~/icare/data/training")
OUT = os.path.expanduser("~/icare/results")
cache = f"{OUT}/features_example.npz"
ids = find_data_folders(DATA)

def meta(pid):
    m = load_challenge_data(DATA, pid)
    return dict(patient=pid, hospital=get_hospital(m), age=get_age(m), sex=get_sex(m),
                rosc=get_rosc(m), ohca=get_ohca(m), shockable=get_shockable_rhythm(m),
                ttm=get_ttm(m), outcome=get_outcome(m), cpc=get_cpc(m))
df = pd.DataFrame([meta(p) for p in ids])

if os.path.exists(cache):
    X = np.load(cache)["X"]
else:
    X = np.vstack(Parallel(n_jobs=8, verbose=5)(delayed(get_features)(DATA, p) for p in ids))
    np.savez(cache, X=X)
y = df["outcome"].astype(int).values

def fit_predict(tr, te):
    imp = SimpleImputer().fit(X[tr])
    clf = RandomForestClassifier(n_estimators=123, max_leaf_nodes=456, random_state=789,
                                 n_jobs=-1).fit(imp.transform(X[tr]), y[tr])
    return clf.predict_proba(imp.transform(X[te]))[:, 1]

strat = df["hospital"].astype(str) + "_" + df["outcome"].astype(str)
df["prob_cv"] = np.nan; df["fold"] = -1
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, strat)):
    df.loc[te, "prob_cv"] = fit_predict(tr, te); df.loc[te, "fold"] = k

df["prob_loho"] = np.nan
for h in sorted(df.hospital.unique()):
    te = np.where(df.hospital == h)[0]; tr = np.where(df.hospital != h)[0]
    df.loc[te, "prob_loho"] = fit_predict(tr, te)

df.to_csv(f"{OUT}/oof_example.csv", index=False)
print("Pacientes:", len(df), "| Features:", X.shape[1], "| Poor:", int(y.sum()))
print("AUROC 5-fold:                    %.3f" % roc_auc_score(y, df.prob_cv))
print("AUROC deixando hospital de fora: %.3f" % roc_auc_score(y, df.prob_loho))
for h, g in df.groupby("hospital"):
    print(f"   hospital {h}: n={len(g):3d}  AUROC={roc_auc_score(g.outcome, g.prob_loho):.3f}")
