"""Real lesson check of board states (no answer key): how much of each state picture is still a person
(the teacher painted into the board), by the same person model, and how much chalk each state holds.

  ~/indic-doc-ocr/.venv/bin/python -m lens.real_check BOARD_DIR [BOARD_DIR ...]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.board2 import chalk  # noqa: E402
from lens.person import PersonMask  # noqa: E402


def main():
    pm = PersonMask()
    for d in sys.argv[1:]:
        d = Path(d)
        st = json.loads((d / "states.json").read_text())["states"]
        long = [s for s in st if s["t_to"] - s["t_from"] >= 10]
        ims = [cv2.imread(str(d / s["file"])) for s in long]
        pers = []
        for k in range(0, len(ims), 4):
            # the person model wants context: the state is padded with board colour to a frame-like shape
            pers += [float(m.mean()) for m in pm(ims[k:k + 4])] if len({i.shape for i in ims[k:k + 4]}) == 1 else \
                [float(pm([i])[0].mean()) for i in ims[k:k + 4]]
        withp = sum(p > 0.01 for p in pers)
        ink = [int(chalk(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32)).sum()) for i in ims]
        print(json.dumps({"dir": str(d), "states": len(st), "states >= 10 s": len(long),
                          "states with a person (>1% of picture)": withp,
                          "mean person % of picture": round(100 * float(np.mean(pers)), 2) if pers else None,
                          "max person %": round(100 * max(pers), 1) if pers else None,
                          "mean chalk px": int(np.mean(ink)) if ink else None}))


if __name__ == "__main__":
    main()
