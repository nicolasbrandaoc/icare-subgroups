import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd, re, glob, os
from sklearn.metrics import roc_auc_score
R = ICARE + "/results"; B = 2000
def load(f):
    d = pd.read_csv(f"{R}/{f}", dtype={"patient": str}); d["patient"] = d.patient.str.zfill(4); return d
grp = {
 "Women": lambda d: d.sex == "Female", "Men": lambda d: d.sex == "Male",
 "<50": lambda d: d.age < 50, "50-64": lambda d: (d.age >= 50) & (d.age < 65), ">=65": lambda d: d.age >= 65, "<65": lambda d: d.age < 65,
 "Non-shockable": lambda d: d.shockable == 0, "Shockable": lambda d: d.shockable == 1,
 "In-hospital": lambda d: d.ohca == 0, "Out-of-hospital": lambda d: d.ohca == 1,
 "33C": lambda d: d.ttm == 33, "36C": lambda d: d.ttm == 36,
 **{f"Hosp {h}": (lambda h: lambda d: d.hospital == h)(h) for h in "ABDEF"}}
def boot_diff(g, seed=42):
    y, a, c = g.outcome.values, g.prob_beegees.values, g.prob_clin.values; r = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = r.integers(0, len(g), len(g))
        if y[i].min() == y[i].max(): continue
        v.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], c[i]))
    return np.array(v)

print("=" * 80); print("TABELA S5 - coorte 341"); print("=" * 80)
d = load("oof_all.csv")
for k in ["Women","Men","<50","50-64",">=65","Non-shockable","Shockable","In-hospital","Out-of-hospital","33C","36C"] + [f"Hosp {h}" for h in "ABDEF"]:
    g = d[grp[k](d)]; y = g.outcome
    ai, cl = roc_auc_score(y, g.prob_beegees), roc_auc_score(y, g.prob_clin); lo, hi = np.percentile(boot_diff(g), [2.5, 97.5])
    print(f"{k:16s} n={len(g):3d} bom/ruim={int((y==0).sum())}/{int((y==1).sum())} | IA {ai:.3f} | clin {cl:.3f} | dif {ai-cl:+.3f} ({lo:+.3f} a {hi:+.3f})")

print("\n" + "=" * 80); print("TABELA S2 - interacoes, coorte 48-72h"); print("=" * 80)
d = load("oof_all_48h.csv")
for a, b in [("Women","Men"), ("Non-shockable","Shockable"), (">=65","<65"), ("In-hospital","Out-of-hospital")]:
    ga, gb = d[grp[a](d)], d[grp[b](d)]
    va, vb = boot_diff(ga, 1), boot_diff(gb, 2); m = min(len(va), len(vb)); v = va[:m] - vb[:m]
    pt = (roc_auc_score(ga.outcome, ga.prob_beegees) - roc_auc_score(ga.outcome, ga.prob_clin)) - (roc_auc_score(gb.outcome, gb.prob_beegees) - roc_auc_score(gb.outcome, gb.prob_clin))
    lo, hi = np.percentile(v, [2.5, 97.5]); p = min(1, 2 * min((v <= 0).mean(), (v >= 0).mean()))
    print(f"{a} vs {b}: {pt:+.3f} ({lo:+.3f} a {hi:+.3f}) p={p:.3f}")

print("\n" + "=" * 80); print("CONTAGEM 607 x 341"); print("=" * 80)
os.chdir(ICARE + "")
print("pastas em data/training:", len(glob.glob("data/training/*/")))
for f in ["all_files.txt", "all_urls.txt"]:
    if not os.path.exists(f): continue
    txt = open(f).read()
    pts = set(re.findall(r"(\d{4})/\d{4}\.txt", txt))
    eeg = re.findall(r"(\d{4})_\d{3}_(\d{3})_EEG\.hea", txt)
    ate72 = {p for p, h in eeg if int(h) <= 72}
    print(f"{f}: pacientes com .txt={len(pts)} | com EEG (qualquer hora)={len({p for p,_ in eeg})} | com EEG ate 72h={len(ate72)}")
