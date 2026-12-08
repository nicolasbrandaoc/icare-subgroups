import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = ICARE + "/results"
def idade(a): return None if pd.isna(a) else "<50" if a < 50 else "50-64" if a < 65 else ">=65"
lab = {"shockable": {True: "Chocável", False: "Não chocável"},
       "ohca": {True: "Extra-hospitalar", False: "Intra-hospitalar"},
       "ttm": {33.0: "TTM 33", 36.0: "TTM 36"}}
for arq, nome in [("oof_all_48h", "48-72h"), ("oof_all", "todos")]:
    df = pd.read_csv(f"{R}/{arq}.csv"); df["Idade"] = df.age.apply(idade)
    rng = np.random.default_rng(42)
    grupos = [("Geral", df)]
    for var, rot in [("sex", "Sexo"), ("Idade", "Idade"), ("shockable", "Ritmo"),
                     ("ohca", "Local"), ("ttm", "TTM"), ("hospital", "Hospital")]:
        for val, g in df.groupby(var): grupos.append((f"{rot}: {lab.get(var, {}).get(val, val)}", g))
    rows = []
    for g_nome, g in grupos:
        y, pb, pc = g.outcome.values, g.prob_beegees.values, g.prob_clin.values
        if y.min() == y.max() or min(y.sum(), len(y) - y.sum()) < 5: continue
        dif = []
        for _ in range(2000):
            i = rng.integers(0, len(g), len(g))
            if y[i].min() != y[i].max(): dif.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pc[i]))
        lo, hi = np.percentile(dif, [2.5, 97.5])
        rows.append(dict(grupo=g_nome, n=len(g), good=int(len(y) - y.sum()), poor=int(y.sum()),
                         beegees=roc_auc_score(y, pb), clinico=roc_auc_score(y, pc),
                         diferenca=roc_auc_score(y, pb) - roc_auc_score(y, pc), ic_l=lo, ic_h=hi,
                         sig="*" if lo > 0 or hi < 0 else ""))
    r = pd.DataFrame(rows); r.to_csv(f"{R}/contrastes_{nome}.csv", index=False)
    print(f"\n========== BEEGees vs Clínico ({nome})")
    print(r.round(3).to_string(index=False))
