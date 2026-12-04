import json, pickle, sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/sagar/teacher-lens")
from lens.lid import vector, LANGS
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
fd = Path.home() / "teacher-lens/runs/lid"
tm = pickle.load(open(Path.home() / "indic-asr/models/lid_v1.pkl", "rb"))["text"]
load = lambda p: [json.loads(l) for l in open(p)]
def XY(rs): return np.array([vector(r, tm) for r in rs]), np.array([r["lang"] for r in rs])
fit = [r for p in sorted(fd.glob("fit_*.jsonl")) for r in load(p)]
X, Y = XY(fit)
oldhm = lambda rs: np.array(["hi" if r["c_hi"] >= r["c_mr"] else "mr" for r in rs])
old = lambda rs: np.array([max(LANGS, key=lambda l: r[f"c_{l}"]) for r in rs])
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
def systems(Xtr, Ytr, Xte, rte):
    flat = mk().fit(Xtr, Ytr).predict(Xte)
    en = mk().fit(Xtr, Ytr == "en").predict(Xte)
    d = Ytr != "en"
    hm_new = mk().fit(Xtr[d], Ytr[d]).predict(Xte)
    return {"old rule": old(rte), "new (all learned)": flat,
            "en learned + hi/mr old rule": np.where(en, "en", oldhm(rte)),
            "en learned + hi/mr learned": np.where(en, "en", hm_new)}
skf = StratifiedKFold(5, shuffle=True, random_state=0)
cv = {}
for tr, te in skf.split(X, Y):
    for k, p in systems(X[tr], Y[tr], X[te], [fit[i] for i in te]).items():
        cv.setdefault(k, []).append((p == Y[te]).mean())
print("cross-validation on fit clips:"); [print(f"  {k:30s} {100*np.mean(v):.1f}") for k, v in cv.items()]
print("\n| test set | n | " + " | ".join(cv) + " |\n|---|---|" + "---|" * len(cv))
tot = {k: 0 for k in cv}; N = 0
for p in sorted(fd.glob("test_*.jsonl")):
    rs = load(p); Xt, Yt = XY(rs)
    s = systems(X, Y, Xt, rs)
    N += len(rs)
    row = []
    for k in cv:
        a = (s[k] == Yt).mean(); tot[k] += a * len(rs); row.append(f"{100*a:.1f}")
    print(f"| {p.stem[5:]} | {len(rs)} | " + " | ".join(row) + " |")
print("| **all** | %d | " % N + " | ".join(f"{100*tot[k]/N:.1f}" for k in cv) + " |")
