"""Has the board changed? Compares the chalk of two board images (same board crop, e.g. two states from
lens/board2.py): ink that appeared and ink that went away, with a small tolerance for chalk that moved by a pixel or
two (camera shake, compression). Used to skip the VLM when the board shows what was already read.

  python lens/board_same.py LESSON_DIR [--vlm vlm_ft_v3h.json]     (measure on a finished lesson)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.board2 import chalk  # noqa: E402

SHIFT = 3            # pixels of tolerance for chalk that moved slightly
MIN_PX = 40          # changes smaller than this many pixels are noise (board2 uses the same event size)
MIN_BLOB = 12        # connected pieces smaller than this are noise, not writing


def ink(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    m = chalk(g).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # single noisy pixels are not ink


def solid(m):
    """pixels of m that belong to a connected piece of at least MIN_BLOB pixels: a written mark is one connected
    stroke; compression noise and chalk at the edge of the threshold are scattered single pixels"""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return int(st[1:, cv2.CC_STAT_AREA][st[1:, cv2.CC_STAT_AREA] >= MIN_BLOB].sum()) if n > 1 else 0


def change(a, b):
    """a, b: ink masks of the same size -> {"new": px, "gone": px, "frac": share of the ink that changed}"""
    k = np.ones((2 * SHIFT + 1, 2 * SHIFT + 1), np.uint8)
    e = 2 * SHIFT + 1  # the image border: a tiny camera shift always moves things in or out of view there
    a, b = a.copy(), b.copy()
    for m in (a, b):
        m[:e], m[-e:], m[:, :e], m[:, -e:] = 0, 0, 0, 0
    new = solid(a & (1 - cv2.dilate(b, k)))
    gone = solid(b & (1 - cv2.dilate(a, k)))
    base = max(int(a.sum()), int(b.sum()), 1)
    return {"new": new, "gone": gone, "frac": round((new + gone) / base, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lesson")
    ap.add_argument("--vlm", default="vlm_ft_v3h.json")
    a = ap.parse_args()
    bd = Path(a.lesson) / "board"
    rows = json.loads((bd / a.vlm).read_text())
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    prev = None
    for r in rows:
        m = ink(cv2.imread(str(bd / r["file"])))
        if prev is not None:
            c = change(m, prev[0])
            same_text = chrf.sentence_score(r["text"], [prev[1]["text"]]).score if r["text"] and prev[1]["text"] else 0.0
            print(f'{prev[1]["file"]} -> {r["file"]}  ink {int(m.sum()):6d}  new {c["new"]:6d}  gone {c["gone"]:6d}  '
                  f'changed {100 * c["frac"]:5.1f}%   VLM text similarity {same_text:5.1f}')
        prev = (m, r)


if __name__ == "__main__":
    main()
