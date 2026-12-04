"""Line images cut out of synthetic boards (vlm.boardsynth, which records each fully visible line's corners after the
camera warp) for training / testing our OCR's line reader on board writing: text, maths and formulas (answers in
the compact spelling of the VLM's LaTeX, vlm/mathform.py: x^{2}-5x+6=0, {3}⁄{a}, 4×5, H2SO4).

Run in the OCR venv:
  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/vlm/board_lines.py \
      --boards ~/teacher-lens/data/boardlines_src/train_math --out ~/teacher-lens/data/board_lines/train_math
  ... --test NAME   -> also a line test set data/eval/NAME (colour crops as the camera gives them, scored by
                       eval.suite like every other line set; the reader's own polarity step handles chalk)

Crops use the OCR project's own jitter_crop (the box noise of a real detector, height 48). Train crops are stored
the way the reader sees them (light-on-dark flipped). A line whose label is longer than the reader's output can
hold (width / 4 time steps, minus the blanks CTC needs between repeated characters) cannot be learned: it is left out
and counted, never silently.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ocr.charset import encodable, normalize
from ocr.doccrops import H, jitter_crop
from ocr.export import polarity

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlm.mathform import to_compact  # noqa: E402  (one meaning, compact spelling: one character per written symbol)

STRIDE = 4  # reader output = one step per 4 input columns (rec wstride)


def ctc_fits(text, width):
    need = len(text) + sum(a == b for a, b in zip(text, text[1:]))
    return need <= width // STRIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default="", help="also write data/eval/<name> (OCR project) as a line test set")
    ap.add_argument("--max_test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out).resolve()
    files = sorted(Path(a.boards).resolve().glob("*.parquet"))
    if not files:
        sys.exit(f"no board files in {Path(a.boards).resolve()}")
    out.mkdir(parents=True, exist_ok=True)
    stats = {"lines": 0, "kept": 0, "not_encodable": 0, "too_long_for_ctc": 0, "bad_crop": 0}
    rows, test = [], []
    for f in files:
        t = pq.read_table(f, columns=["jpg", "lines"])
        for jpg, ann in zip(t.column("jpg").to_pylist(), t.column("lines").to_pylist()):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            for l in json.loads(ann):
                stats["lines"] += 1
                text = normalize(to_compact(l["text"]))
                if not text or not encodable(text):
                    stats["not_encodable"] += 1
                    continue
                if a.test:  # colour crop with detector-like margins, as the page pipeline would cut it
                    q = np.float32(l["quad"])
                    lh = max(4.0, float(np.linalg.norm(q[3] - q[0])))
                    pad = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * lh * 0.15
                    qq = q + pad
                    w = int(max(np.linalg.norm(qq[1] - qq[0]), np.linalg.norm(qq[2] - qq[3])))
                    h = int(max(np.linalg.norm(qq[3] - qq[0]), np.linalg.norm(qq[2] - qq[1])))
                    if w < 6 or h < 6:
                        stats["bad_crop"] += 1
                        continue
                    m = cv2.getPerspectiveTransform(qq, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
                    c = cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
                    if not ctc_fits(text, round(w * H / h)):
                        stats["too_long_for_ctc"] += 1
                        continue
                    test.append((c, text))
                    stats["kept"] += 1
                    continue
                g = jitter_crop(img, l["quad"], rng)
                if g is None:
                    stats["bad_crop"] += 1
                    continue
                if not ctc_fits(text, g.shape[1]):
                    stats["too_long_for_ctc"] += 1
                    continue
                rows.append({"png": cv2.imencode(".png", polarity(g))[1].tobytes(), "text": text, "lang": "board"})
                stats["kept"] += 1
    if not stats["kept"]:
        sys.exit(f"no usable lines: {stats}")
    if rows:
        for k in range(0, len(rows), 20000):
            pd.DataFrame(rows[k:k + 20000]).to_parquet(out / f"part-{k // 20000:05d}.parquet")
    if a.test:
        from eval.suite import EV
        d = EV / a.test
        (d / "images").mkdir(parents=True, exist_ok=True)
        rng.shuffle(test)
        test = test[:a.max_test]
        for i, (c, _) in enumerate(test):
            cv2.imwrite(str(d / "images" / f"{i:04d}.png"), c)
        (d / "gt.json").write_text(json.dumps([t for _, t in test], ensure_ascii=False), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"kind": "line", "source": "teacher-lens boardsynth --test (held-out "
                                                 "fonts and corpus lines)", "licence": "ours", "n": len(test)}))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
