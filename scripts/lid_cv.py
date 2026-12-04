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
fit = [r for p in sorted(fd.glob("fit_*.jsonl")) for r in load(p)]
X = np.array([vector(r, tm) for r in fit]); Y = np.array([r["lang"] for r in fit])
old = np.array([max(LANGS, key=lambda l: r[f"c_{l}"]) for r in fit])
def flat(cw, C):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=cw))
class TwoStage:
    def __init__(self, C): self.C = C
    def fit(self, X, Y):
        self.a = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000)).fit(X, Y == "en")
        d = Y != "en"
        self.b = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000)).fit(X[d], Y[d]); return self
    def predict(self, X):
        e = self.a.predict(X); hm = self.b.predict(X); return np.where(e, "en", hm)
cands = {f"flat bal C={C}": flat("balanced", C) for C in (0.1, 1, 10)}
cands.update({f"flat C={C}": flat(None, C) for C in (0.1, 1, 10)})
cands.update({f"two-stage C={C}": (lambda C=C: TwoStage(C)) for C in (0.1, 1, 10)})
skf = StratifiedKFold(5, shuffle=True, random_state=0)
print("old rule on fit clips", round(100 * (old == Y).mean(), 1))
for n, mk in cands.items():
    acc = []
    for tr, te in skf.split(X, Y):
        m = mk().fit(X[tr], Y[tr]); acc.append((m.predict(X[te]) == Y[te]).mean())
    print(f"{n:20s} cv {100*np.mean(acc):.1f}")
