"""Offline transcript of a whole lesson with our speech models (Hindi, Marathi IndicConformer; English Parakeet).

  cd ~/indic-asr && .venv/bin/python ~/teacher-lens/lens/transcribe.py AUDIO.wav OUT.json [--langs hi,mr,en] [--probe 40]

1. Silero VAD finds speech; pauses >= 0.5 s end an utterance; utterances longer than 15 s are cut at their
   longest inner pause (the same rules as the live service).
2. Language per utterance: every candidate model's CTC confidence (mean best-token probability over non-blank
   frames) is compared; the most confident model decodes the utterance with its accurate transducer head.
   --probe N: only the first N utterances, with every language's text, to check the choice by eye.
-> [{"start", "end", "lang", "conf": {lang: c}, "text"}]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path.home() / "indic-asr"))
from asr.stream import MODELS, Engine  # noqa: E402

SR = 16000
PAUSE_S, MAX_UTT_S = 0.5, 15.0


def utterances(wav):
    import silero_vad
    vad = silero_vad.load_silero_vad(onnx=True)
    ts = silero_vad.get_speech_timestamps(torch.from_numpy(wav), vad, sampling_rate=SR, threshold=0.35,
                                          min_silence_duration_ms=int(PAUSE_S * 1000), speech_pad_ms=150)
    out = []
    for t in ts:  # split long ones into <= 15 s pieces (cut where the energy is lowest)
        a, b = t["start"], t["end"]
        while (b - a) / SR > MAX_UTT_S:
            lo, hi = a + int(5 * SR), a + int(MAX_UTT_S * SR)
            e = np.convolve(wav[lo:hi] ** 2, np.ones(1600) / 1600, mode="same")
            cut = lo + int(np.argmin(e))
            out.append((a, cut))
            a = cut
        out.append((a, b))
    return out


def confidence(eng, seg):
    with torch.no_grad():
        f, n = eng.m.preprocessor(input_signal=torch.from_numpy(seg)[None], length=torch.tensor([len(seg)]))
    logp = eng.sess.run(None, {eng.inputs[0]: f.numpy(), eng.inputs[1]: n.numpy()})[0][0]
    best = logp.argmax(-1)
    keep = best != eng.blank
    if not keep.any():
        return 0.0
    return float(np.exp(logp.max(-1)[keep]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--langs", default="hi,mr,en")
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--lid", action="store_true", help="language by sound + words (lens/lid.py, fitted on public clips)")
    a = ap.parse_args()
    wav, sr = sf.read(a.audio, dtype="float32")
    assert sr == SR and wav.ndim == 1, "16 kHz mono expected"
    langs = a.langs.split(",")
    T = {"load": time.time()}
    eng = {l: Engine(MODELS[l], threads=a.threads) for l in langs}
    lid = None
    if a.lid:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from lens.lid import LID
        lid = LID(eng)
    T["load"] = time.time() - T["load"]
    t1 = time.time()
    utts = utterances(wav)
    T["vad"] = time.time() - t1
    T["language"] = T["decode"] = 0.0
    print(f"{len(wav) / SR / 60:.1f} min audio, {len(utts)} utterances, speech {sum(b - a for a, b in utts) / SR / 60:.1f} min",
          flush=True)
    if a.probe:
        utts = utts[:a.probe]
    res, t0 = [], time.time()
    for k, (s, e) in enumerate(utts):
        seg = wav[s:e]
        t1 = time.time()
        if lid is not None:
            best, probs, feats = lid(seg)
            conf = {l: feats[f"c_{l}"] for l in langs}
        else:
            conf = {l: round(confidence(eng[l], seg), 3) for l in langs}
            best = max(conf, key=conf.get)
        T["language"] += time.time() - t1
        r = {"start": round(s / SR, 2), "end": round(e / SR, 2), "lang": best, "conf": conf}
        if lid is not None:
            r["p"] = probs
        t1 = time.time()
        if a.probe:
            r["all"] = {l: eng[l].tidy(eng[l].final_text(seg)) for l in langs}
            r["text"] = r["all"][best]
        else:
            r["text"] = eng[best].tidy(eng[best].final_text(seg))
        T["decode"] += time.time() - t1
        res.append(r)
        if k % 50 == 0:
            print(k, f"{time.time() - t0:.0f}s", r["lang"], r["text"][:80], flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    T = {k: round(v, 1) for k, v in T.items()}
    Path(a.out).with_suffix(".timing.json").write_text(json.dumps({"audio_s": round(len(wav) / SR, 1), **T}))
    print("DONE", len(res), {l: sum(r["lang"] == l for r in res) for l in langs}, "seconds", T)


if __name__ == "__main__":
    main()
