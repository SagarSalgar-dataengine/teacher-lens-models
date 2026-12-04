"""Self-test of the "board unchanged" check (lens/board_same.py) on real board states of a finished lesson.
  must say UNCHANGED: the same board re-saved as JPEG q70, moved by 1-2 px, 12% darker / brighter
  must say CHANGED:   every pair of consecutive states, and a state with one short stroke added
  python lens/board_same_test.py LESSON_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.board_same import MIN_PX, change, ink  # noqa: E402


def same(c):
    return c["new"] < MIN_PX and c["gone"] < MIN_PX


def shift(img, dx, dy):
    """the camera moved a little: shifted, edges repeated (no wrap-around)"""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)


def main():
    bd = Path(sys.argv[1]) / "board"
    files = [s["file"] for s in json.loads((bd / "states.json").read_text())["states"] if s["t_to"] - s["t_from"] >= 10]
    imgs = [cv2.imread(str(bd / f)) for f in files]
    bad = 0
    for f, im in zip(files, imgs):
        m = ink(im)
        for name, v in (("jpeg q70", jpeg(im, 70)),
                        ("moved 1px", shift(im, 1, 0)), ("moved 2px", shift(im, 1, 2)),
                        ("12% darker", np.clip(im * 0.88, 0, 255).astype(np.uint8)),
                        ("12% brighter", np.clip(im * 1.12, 0, 255).astype(np.uint8))):
            c = change(ink(v), m)
            if not same(c):
                bad += 1
                print(f"WRONG (should be unchanged) {f} {name}: {c}")
        w = im.copy()  # one short chalk stroke, about the size of a small digit
        h, W = w.shape[:2]
        cv2.line(w, (W // 2, h // 2), (W // 2 + 12, h // 2 + 14), (235, 235, 235), 3)
        c = change(ink(w), m)
        if same(c):
            bad += 1
            print(f"WRONG (should be changed) {f} one stroke added: {c}")
    for i in range(1, len(imgs)):
        c = change(ink(imgs[i]), ink(imgs[i - 1]))
        if same(c):
            bad += 1
            print(f"WRONG (should be changed) {files[i - 1]} -> {files[i]}: {c}")
    n = len(files) * 6 + len(files) - 1
    print(f"{n - bad}/{n} right ({len(files)} real board states)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
