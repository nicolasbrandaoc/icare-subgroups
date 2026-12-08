import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
R = ICARE + "/results"
X = np.load(f"{R}/features_example.npz")["X"]
df = pd.read_csv(f"{R}/oof_example.csv", dtype={"patient": str})
y = df.outcome.astype(int).values
sets = {"clin": list(range(0, 8)), "eeg": list(range(8, 16)), "all": list(range(0, 16))}
print("Pacientes sem features de EEG:", int(np.isnan(X[:, 8:16]).all(axis=1).sum()), "de", len(X))
strat = df.hospital.astype(str) + "_" + df.outcome.astype(str)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, strat))
for nome, cols in sets.items():
    Xs = X[:, cols]; p = np.full(len(y), np.nan)
    for tr, te in folds:
        imp = SimpleImputer().fit(Xs[tr])
        clf = RandomForestClassifier(n_estimators=123, max_leaf_nodes=456, random_state=789,
                                     n_jobs=-1).fit(imp.transform(Xs[tr]), y[tr])
        p[te] = clf.predict_proba(imp.transform(Xs[te]))[:, 1]
    df[f"prob_{nome}"] = p
    print(f"AUROC {nome:4s}: {roc_auc_score(y, p):.3f}")
df.to_csv(f"{R}/oof_variants.csv", index=False)
