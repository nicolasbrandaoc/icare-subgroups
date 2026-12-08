import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
R = ICARE + "/results"
df = pd.read_csv(f"{R}/oof_all_48h.csv", dtype={"patient": str})
for c in ("ohca", "shockable"):
    df[c] = df[c].map(lambda v: None if pd.isna(v) else ("True" if str(v).strip().lower() in ("true", "1", "1.0") else "False"))
print("Checagem:", df.shockable.value_counts(dropna=False).to_dict(), df.ohca.value_counts(dropna=False).to_dict())
rng = np.random.default_rng(42); B = 2000
pd.set_option("display.width", 200)

print("=" * 70); print("1) PERFIL: MULHERES x HOMENS (48-72h)"); print("=" * 70)
def perfil(g):
    return pd.Series({"n": len(g), "idade_media": g.age.mean(), "idade_mediana": g.age.median(),
        "%_65+": 100 * (g.age >= 65).mean(), "%_nao_chocavel": 100 * (g.shockable == "False").mean(),
        "%_intra_hosp": 100 * (g.ohca == "False").mean(), "ROSC_mediana_min": g.rosc.median(),
        "%_TTM33": 100 * (g.ttm == 33).mean(), "%_desfecho_ruim": 100 * g.outcome.mean()})
print(df[df.sex.isin(["Female", "Male"])].groupby("sex").apply(perfil).T.round(1))
print("\nHospital (% por sexo):")
print((pd.crosstab(df.hospital, df.sex, normalize="columns") * 100).round(1))

print("\n" + "=" * 70); print("2) TESTE DE INTERACAO: vantagem da IA difere entre grupos?"); print("=" * 70)
def dif(g):
    return roc_auc_score(g.outcome, g.prob_beegees) - roc_auc_score(g.outcome, g.prob_clin)
def boot(g):
    y = g.outcome.values
    while True:
        i = rng.integers(0, len(g), len(g))
        if y[i].min() != y[i].max(): return dif(g.iloc[i])
contrastes = [("Sexo", df.sex == "Female", df.sex == "Male", "Mulheres", "Homens"),
              ("Ritmo", df.shockable == "False", df.shockable == "True", "Nao chocavel", "Chocavel"),
              ("Idade", df.age >= 65, df.age < 65, ">=65", "<65"),
              ("Local", df.ohca == "False", df.ohca == "True", "Intra-hosp", "Extra-hosp")]
for nome, m1, m2, l1, l2 in contrastes:
    g1, g2 = df[m1], df[m2]
    obs = dif(g1) - dif(g2)
    bs = np.array([boot(g1) - boot(g2) for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    print(f"{nome:6s}: vantagem IA em {l1} = {dif(g1):+.3f} | em {l2} = {dif(g2):+.3f} | "
          f"interacao = {obs:+.3f} (IC {lo:+.3f} a {hi:+.3f}) p~{p:.3f}")

print("\n" + "=" * 70); print("3) ERROS PERIGOSOS: desfecho BOM classificado como RUIM"); print("=" * 70)
good = df[df.outcome == 0]
print(f"Pacientes com desfecho bom: {len(good)}")
for col, nome in [("prob_beegees", "IA (BEEGees)"), ("prob_clin", "Clinico")]:
    fpr, tpr, thr = roc_curve(df.outcome, df[col])
    t95 = thr[fpr <= 0.05].min()
    for t, rot in [(0.5, "limiar 0,5"), (t95, f"limiar esp.95% ({t95:.2f})")]:
        fp = good[good[col] >= t]
        tp = ((df.outcome == 1) & (df[col] >= t)).sum()
        print(f"\n{nome} | {rot}: {len(fp)} de {len(good)} bons rotulados como ruins "
              f"({100*len(fp)/len(good):.0f}%); acerta {tp} de {int(df.outcome.sum())} ruins")
        if 0 < len(fp) <= 25:
            print(fp[["patient", "sex", "age", "shockable", "ohca", "hospital", "last_hour", "cpc"]]
                  .assign(prob=fp[col].round(2)).sort_values("prob", ascending=False).to_string(index=False))
        elif len(fp) > 25:
            print("  perfil dos erros:", f"mulheres {100*(fp.sex=='Female').mean():.0f}%,",
                  f"nao chocavel {100*(fp.shockable=='False').mean():.0f}%,",
                  f"intra-hosp {100*(fp.ohca=='False').mean():.0f}%,", f"idade media {fp.age.mean():.0f}")
            print("  por hospital:", fp.hospital.value_counts().to_dict())
