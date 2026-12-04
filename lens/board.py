"""Clean board images from a fixed classroom camera: the teacher is removed, one image per board state.

  python lens/board.py OUTDIR       (uses OUTDIR/frames/*.jpg, one frame every 2 s, made by lens/frames.py)

1. Board area: the largest dark, roughly rectangular region of the median frame (blackboard / greenboard).
   For a whiteboard this rule must change; it is reported, never guessed silently.
2. Teacher removal: per-pixel median over a sliding 24 s window (12 frames). Someone moving in front of the
   board disappears; writing that stays for most of the window remains.
3. Board states: the cleaned board is compared every 2 s; when ink disappears (erasing) the state before is
   kept; the last state is kept too. Each state = the fullest board before something was wiped.
-> OUTDIR/board/state_XX.jpg + OUTDIR/board/states.json [{"file", "t_from", "t_to", "ink"}]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
EVERY_S, WIN = 2.0, 12


def board_box(med):
    g = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    dark = (g < np.percentile(g, 40)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = st[k]
    fill = a / (w * h)
    print(f"board box x={x} y={y} w={w} h={h} ({w * h / g.size:.0%} of frame, {fill:.0%} filled)", flush=True)
    if fill < 0.6 or w * h < 0.1 * g.size:
        raise SystemExit("no clear dark board found: check the camera view (whiteboard?) before going on")
    return x, y, w, h


def ink(img):
    """amount of chalk: bright strokes on the dark board (top-hat removes the uneven board shade)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    return th > 40


def main():
    out = Path(sys.argv[1])
    files = sorted((out / "frames").glob("*.jpg"))
    frames = [cv2.imread(str(f)) for f in files[::max(1, len(files) // 60)]]
    x, y, w, h = board_box(np.median(np.stack(frames), 0).astype(np.uint8))
    pad = 6
    crop = lambda im: im[y + pad:y + h - pad, x + pad:x + w - pad]
    bd = out / "board"
    bd.mkdir(exist_ok=True)
    buf, clean = [], []
    for i, f in enumerate(files):
        buf.append(crop(cv2.imread(str(f))))
        if len(buf) > WIN:
            buf.pop(0)
        if len(buf) == WIN and i % 2 == 0:
            clean.append((i - WIN // 2, np.median(np.stack(buf), 0).astype(np.uint8)))
    inks = [ink(c) for _, c in clean]
    states, start = [], 0
    for k in range(1, len(clean)):
        lost = (inks[k - 1] & ~cv2.dilate(inks[k].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).sum()
        if lost > 0.15 * max(1, inks[k - 1].sum()) and inks[k - 1].sum() > 2000:  # a real wipe, not noise
            states.append((start, k - 1))
            start = k
    states.append((start, len(clean) - 1))
    res = []
    for n, (a, b) in enumerate(states):
        t, img = clean[b]
        name = f"state_{n:02d}.jpg"
        cv2.imwrite(str(bd / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        res.append({"file": name, "t_from": round(clean[a][0] * EVERY_S), "t_to": round(t * EVERY_S),
                    "ink": int(inks[b].sum())})
        print(res[-1], flush=True)
    (bd / "states.json").write_text(json.dumps({"box": [int(x), int(y), int(w), int(h)], "states": res}, indent=1))
    print("DONE", len(res))


if __name__ == "__main__":
    main()
