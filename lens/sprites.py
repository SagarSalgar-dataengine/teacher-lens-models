"""Teacher cut-outs (RGBA) from a real lesson, to put a real-looking person in front of synthetic test boards.
Only the person standing in front of the board is taken (top of the person inside the board's height); the
cut-outs stay on our server (data/sprites), they are never shared.

  ~/uns/bin/python -m lens.sprites runs/lesson_class9 data/sprites [--n 40]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.person import PersonMask  # noqa: E402


def main():
    les, out = Path(sys.argv[1]), Path(sys.argv[2])
    n_want = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 40
    out.mkdir(parents=True, exist_ok=True)
    bx, by, bw, bh = json.loads((les / "board" / "states.json").read_text())["box"]
    files = sorted((les / "frames").glob("*.jpg"))
    pick = files[::max(1, len(files) // (n_want * 4))]
    pm = PersonMask()
    got = 0
    for k in range(0, len(pick), 8):
        ims = [cv2.imread(str(f)) for f in pick[k:k + 8]]
        for f, im, m in zip(pick[k:k + 8], ims, pm(ims)):
            n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            for j in range(1, n):
                x, y, w, h, area = st[j]
                # the teacher: starts inside the board's height, is tall, overlaps the board sideways
                if y < by + 0.6 * bh and h > 0.45 * bh and x < bx + bw and x + w > bx and area > 0.02 * m.size:
                    a = (lab[y:y + h, x:x + w] == j).astype(np.uint8) * 255
                    a = cv2.GaussianBlur(cv2.dilate(a, np.ones((5, 5), np.uint8)), (0, 0), 1.5)  # real edge pixels too
                    rgba = np.dstack([im[y:y + h, x:x + w], a])
                    cv2.imwrite(str(out / f"t_{got:03d}.png"), rgba)
                    got += 1
        if got >= n_want:
            break
    print("DONE", got, "cut-outs")


if __name__ == "__main__":
    main()
