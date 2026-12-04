"""Our OCR's reading of each training image, used as a hint the VLM learns to check and correct.
Only images our OCR never trained on (fresh seeds / boards), else the hints would be unrealistically perfect.

  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/vlm/hints.py --src DIR --kind block --out DIR \
      [--limit N] [--part K --parts P] [--rec export/rec_v37o/rec_fp32.onnx] [--corrupt 0.35]
-> parquet {img, text, hint, kind, hint_kind}

--corrupt P: a share P of the hints is replaced by the ways our OCR really fails (seen on the class-9 boards and the
board tests), the answer staying the true text, so the VLM learns to use a hint only as far as the image supports it:
  other    : the reading of a DIFFERENT image (confident, fluent, wrong)
  noise    : symbol / digit soup, incl. Devanagari digits (what made ft_v2h loop on a real board)
  partial  : only the first part (lines the OCR missed)
  repeat   : a hint line repeated several times (must not be copied as repetition)
"""
import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

cv2.setNumThreads(1)


NOISE = "0123456789०१२३४५६७८९+-=×÷()[]{}/.,:;'|_^~*#%@&<>?!" + "lIoOsSzZ"


def corrupt(rows, p, rng):
    """replace a share p of hints (in place) by realistic OCR failures; the answer is never changed"""
    hints = [r["hint"] for r in rows]
    for r in rows:
        if rng.random() >= p:
            continue
        kind = rng.choice(["other", "noise", "partial", "repeat", "empty"])
        h = r["hint"] or ""
        if kind == "empty":  # the OCR found nothing (seen on a nearly empty class-9 board: ft_v3h then looped)
            h = ""
        elif kind == "other" and len(rows) > 1:
            h = rng.choice([x for x in hints if x != r["hint"]] or [h])
        elif kind == "noise":
            n = max(8, int(len(h) * rng.uniform(0.4, 1.2)))
            h = " ".join("".join(rng.choice(NOISE) for _ in range(rng.randint(1, 6))) for _ in range(n // 4))
        elif kind == "partial":
            h = h[:max(1, int(len(h) * rng.uniform(0.1, 0.5)))]
        else:
            ls = [l for l in h.split("\n") if l.strip()] or [h]
            k = rng.randrange(len(ls))
            ls[k:k + 1] = [ls[k]] * rng.randint(3, 6)
            h = "\n".join(ls)
        r["hint"], r["hint_kind"] = h, kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--kind", required=True, choices=["line", "block"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rec", default="", help="OCR line reader (relative to the OCR project); default = its settings")
    ap.add_argument("--corrupt", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_empty", action="store_true", help="keep images whose answer is empty (empty boards)")
    a = ap.parse_args()
    import pandas as pd
    from ocr.document import Reader, defaults
    from ocr.export import run
    ocr_root = Path.home() / "indic-doc-ocr"
    R = Reader(rec=ocr_root / (a.rec or defaults().get("rec", "export/rec_v31o/rec_fp32.onnx")), threads=a.threads)
    print("hint reader:", a.rec or defaults().get("rec"), flush=True)
    rows, n = [], 0
    for f in sorted(glob.glob(str(Path(a.src).expanduser() / "*.parquet"))):
        t = pq.read_table(f).to_pydict()
        img = t.get("jpg") or t.get("png")
        txt = ["\n".join(l["text"] for l in json.loads(x)["lines"] if l["text"].strip()) for x in t["ann"]] \
            if "ann" in t else t["text"]
        for b, x in zip(img, txt):
            if a.limit and n >= a.limit:
                break
            n += 1
            if n % a.parts != a.part or (not x.strip() and not a.keep_empty):
                continue
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if a.kind == "line":
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                h, w = g.shape
                g = cv2.resize(g, (min(2400, max(8, round(w * 48 / h))), 48),
                               interpolation=cv2.INTER_AREA if h > 48 else cv2.INTER_CUBIC)
                hint = run(R.rec, g)
            else:
                hint = R.read(im)["text"]
            rows.append({"img": b, "text": x, "hint": hint, "kind": a.kind, "hint_kind": "ocr"})
    if a.corrupt:
        corrupt(rows, a.corrupt, random.Random(a.seed * 1000 + a.part))
    print("hint kinds:", dict(Counter(r["hint_kind"] for r in rows)), flush=True)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out / f"part-{a.part:05d}.parquet")
    print("DONE", out, a.part, len(rows))


if __name__ == "__main__":
    main()
