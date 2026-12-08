import os; ICARE = os.environ.get("ICARE_DIR", os.path.expanduser("~/icare"))
import os, sys, re, subprocess, pathlib, pandas as pd
REPO, PY, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
DATA = ICARE + "/data/training"
W = f"{ICARE}/cv/{NAME}"
base = pd.read_csv(ICARE + "/results/oof_example.csv", dtype={"patient": str})
env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib/wsl/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
for k in sorted(base.fold.unique()):
    model, out = f"{W}/model_{k}", f"{W}/out_{k}"
    if os.path.exists(f"{out}/.done"):
        print(f"fold {k}: já concluído", flush=True); continue
    for split, ids in [("train", base[base.fold != k].patient), ("test", base[base.fold == k].patient)]:
        d = f"{W}/{split}_{k}"; os.makedirs(d, exist_ok=True)
        for p in ids:
            if not os.path.exists(f"{d}/{p}"): os.symlink(f"{DATA}/{p}", f"{d}/{p}")
    with open(f"{W}/fold_{k}.log", "a") as log:
        print(f"fold {k}: treinando ({(base.fold != k).sum()} pacientes)...", flush=True)
        if os.path.exists(f"{model}/.trained"):
            print(f"fold {k}: modelo já treinado, pulando treino", flush=True)
        else:
            subprocess.run([PY, "train_model.py", f"{W}/train_{k}", model], cwd=REPO, env=env, stdout=log, stderr=log, check=True)
            open(f"{model}/.trained", "w").close()
        print(f"fold {k}: prevendo ({(base.fold == k).sum()} pacientes)...", flush=True)
        subprocess.run([PY, "run_model.py", model, f"{W}/test_{k}", out], cwd=REPO, env=env, stdout=log, stderr=log, check=True)
    open(f"{out}/.done", "w").close()
    print(f"fold {k}: concluído", flush=True)
probs = {}
for k in base.fold.unique():
    for f in pathlib.Path(f"{W}/out_{k}").glob("*/*.txt"):
        m = re.search(r"Outcome Probability:\s*(\S+)", f.read_text())
        probs[f.parent.name] = float(m.group(1)) if m else float("nan")
base[f"prob_{NAME}"] = base.patient.map(probs)
base.to_csv(f"{ICARE}/results/oof_{NAME}.csv", index=False)
print("Pacientes sem predição:", int(base[f"prob_{NAME}"].isna().sum()))
