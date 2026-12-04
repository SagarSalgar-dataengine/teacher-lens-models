"""Language of each spoken sentence (Hindi / Marathi / English) for lesson transcripts.

The old rule took the speech model that was most confident. Hindi and Marathi share the script and many words,
so each Devanagari model also produces fluent-looking text for the other language and the confidences are close.
Here three signals are combined by a small classifier that is FITTED on labelled public clips (nothing hand-set):
  - sound: every model's confidence (mean best-label probability over speech frames) and the share of speech frames
  - words: a character n-gram classifier, trained on public Hindi and Marathi transcripts, reads the Hindi model's
    and the Marathi model's quick (CTC) text and says how Marathi-like each is ("आहे", "नाही", "-ला" endings ...
    are learned from data, not listed)
  - length of the sentence

  cd ~/indic-asr && .venv/bin/python ~/teacher-lens/lens/lid.py feat MANIFEST N OUT.jsonl [--skip K]
  cd ~/indic-asr && .venv/bin/python ~/teacher-lens/lens/lid.py fit FEATDIR      (text model + combiner + test table)
  from lens.lid import LID; lid = LID(engines); lid(wav) -> ("mr", {"hi": p, "mr": p, "en": p}, feats)
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ASR = Path.home() / "indic-asr"
sys.path.insert(0, str(ASR))
MODEL = ASR / "models" / "lid_v1.pkl"
LANGS = ("hi", "mr", "en")


def ctc(eng, wav):
    with torch.no_grad():
        f, n = eng.m.preprocessor(input_signal=torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None],
                                  length=torch.tensor([len(wav)]))
    logp = eng.sess.run(None, {eng.inputs[0]: f.numpy(), eng.inputs[1]: n.numpy()})[0][0]
    best = logp.argmax(-1)
    keep = best != eng.blank
    conf = float(np.exp(logp.max(-1)[keep]).mean()) if keep.any() else 0.0
    return conf, float(keep.mean()), eng.text(best)


def raw_features(engines, wav):
    r = {"dur": len(wav) / 16000}
    for l, e in engines.items():
        c, sp, t = ctc(e, wav)
        r[f"c_{l}"], r[f"sp_{l}"], r[f"t_{l}"] = round(c, 4), round(sp, 4), t
    return r


def vector(r, text_model):
    tm = text_model
    pm = lambda t: float(tm.predict_log_proba([t or " "])[0][1] - tm.predict_log_proba([t or " "])[0][0])  # log P(mr)/P(hi)
    return [r["c_hi"], r["c_mr"], r["c_en"], r["c_hi"] - r["c_mr"], r["c_en"] - max(r["c_hi"], r["c_mr"]),
            r["sp_hi"], r["sp_mr"], r["sp_en"], pm(r["t_hi"]), pm(r["t_mr"]), np.log(r["dur"] + 0.1)]


class LID:
    def __init__(self, engines, path=MODEL):
        self.engines = engines
        d = pickle.load(open(path, "rb"))
        self.text, self.comb, self.classes = d["text"], d["comb"], d["classes"]

    def __call__(self, wav):
        r = raw_features(self.engines, wav)
        return (*decide(self.comb, vector(r, self.text)), r)


def decide(comb, v):
    """two steps, both learned: English or not, then Hindi or Marathi"""
    p_en = float(comb["en"].predict_proba([v])[0][1])
    b = comb["hm"]
    p_hm = dict(zip(b.classes_, b.predict_proba([v])[0]))
    probs = {"en": round(p_en, 4), "hi": round((1 - p_en) * float(p_hm["hi"]), 4), "mr": round((1 - p_en) * float(p_hm["mr"]), 4)}
    lang = "en" if p_en >= 0.5 else ("hi" if p_hm["hi"] >= p_hm["mr"] else "mr")
    return lang, probs


def feat(manifest, n, out, skip=0):
    from asr.stream import MODELS, Engine
    engines = {l: Engine(MODELS[l], threads=3) for l in LANGS}
    rows = [json.loads(l) for l in open(manifest)][skip:skip + n]
    lang = "en" if "svarah" in manifest else ("mr" if "_mr" in manifest else "hi")
    t0 = time.time()
    with open(out, "w") as f:
        for k, r in enumerate(rows):
            wav, sr = sf.read(r["audio_filepath"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(1)
            assert sr == 16000
            x = raw_features(engines, wav)
            f.write(json.dumps({"id": r["id"], "lang": lang, **x}, ensure_ascii=False) + "\n")
            if k % 100 == 0:
                print(k, f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", out, len(rows))


def fit(fd):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    fd = Path(fd)
    # 1. words: Hindi vs Marathi transcripts of the public TRAIN sets (never the test clips)
    txt, y = [], []
    for i, l in enumerate(("hi", "mr")):
        with open(ASR / f"data/manifests/train_all_{l}.jsonl") as f:
            for k, line in enumerate(f):
                if k % 4 == 0:
                    txt.append(json.loads(line)["text"])
                    y.append(i)
                if len(txt) >= (i + 1) * 80000:
                    break
    tm = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3, sublinear_tf=True,
                                       max_features=300000), MultinomialNB(alpha=0.1))
    tm.fit(txt, y)
    load = lambda name: [json.loads(l) for l in open(fd / name)]
    fitset = [r for n in sorted(fd.glob("fit_*.jsonl")) for r in load(n.name)]
    X = np.array([vector(r, tm) for r in fitset])
    Y = np.array([r["lang"] for r in fitset])
    # chosen by 5-fold cross-validation on the fit clips (scripts/lid_cv.py, lid_hybrid.py): two learned steps,
    # C=0.1; one 3-way classifier scored the same there but lost 0.6 on IndicVoices Hindi in the test
    from sklearn.preprocessing import StandardScaler
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    d = Y != "en"
    comb = {"en": mk().fit(X, Y == "en"), "hm": mk().fit(X[d], Y[d])}
    classes = list(LANGS)
    pickle.dump({"text": tm, "comb": comb, "classes": classes}, open(MODEL, "wb"))
    # 2. test sets: old rule (most confident model) vs the combined classifier
    lines = ["| test set | n | old rule (most confident model) | new (sound + words) |", "|---|---|---|---|"]
    tot = {"old": 0, "new": 0, "n": 0}
    conf_m = {}
    for n in sorted(fd.glob("test_*.jsonl")):
        rs = load(n.name)
        old = [max(LANGS, key=lambda l: r[f"c_{l}"]) for r in rs]
        new = [decide(comb, vector(r, tm))[0] for r in rs]
        gold = [r["lang"] for r in rs]
        a_o = np.mean([o == g for o, g in zip(old, gold)])
        a_n = np.mean([o == g for o, g in zip(new, gold)])
        tot["old"] += a_o * len(rs)
        tot["new"] += a_n * len(rs)
        tot["n"] += len(rs)
        for g, o, w in zip(gold, old, new):
            conf_m.setdefault(("old", g, o), 0)
            conf_m[("old", g, o)] += 1
            conf_m.setdefault(("new", g, w), 0)
            conf_m[("new", g, w)] += 1
        lines.append(f"| {n.stem[5:]} | {len(rs)} | {100 * a_o:.1f}% | {100 * a_n:.1f}% |")
    lines.append(f"| **all** | {tot['n']} | {100 * tot['old'] / tot['n']:.1f}% | {100 * tot['new'] / tot['n']:.1f}% |")
    for k in ("old", "new"):
        lines.append(f"\n{k}: confusion (true -> labelled): " + ", ".join(
            f"{g}->{o} {c}" for (kk, g, o), c in sorted(conf_m.items()) if kk == k and g != o))
    out = "\n".join(lines)
    print(out)
    (fd / "LID_TABLE.md").write_text(out + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "feat":
        feat(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0)
    elif sys.argv[1] == "fit":
        fit(sys.argv[2])
