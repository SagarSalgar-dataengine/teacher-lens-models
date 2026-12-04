"""Board snapshots from a lesson video: one frame every 2 s, grouped into stretches where the picture is stable,
the sharpest frame of each stretch kept. Then our OCR reads each snapshot.

  python lens/frames.py VIDEO OUTDIR            (OCR venv; ffmpeg must be installed)
-> OUTDIR/frames/*.jpg (every 2 s), OUTDIR/keyframes.json [{"t", "file", "sharp", "ocr"}]
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
EVERY_S = 2.0
CHANGE = 6.0     # mean abs grey difference (0-255) on a small copy that starts a new stretch


def main():
    video, out = Path(sys.argv[1]), Path(sys.argv[2])
    fr = out / "frames"
    fr.mkdir(parents=True, exist_ok=True)
    if not any(fr.iterdir()):
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(video), "-vf",
                        f"fps=1/{EVERY_S},scale='min(1920,iw)':-2", "-q:v", "2", str(fr / "%05d.jpg")], check=True)
    files = sorted(fr.glob("*.jpg"))
    small, sharp = [], []
    for f in files:
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        small.append(cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32))
        sharp.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    groups, cur = [], [0]
    for i in range(1, len(files)):
        if np.abs(small[i] - small[cur[0]]).mean() > CHANGE:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    keys = [max(g, key=lambda i: sharp[i]) for g in groups if len(g) >= 2]  # at least 4 s stable
    print(f"{len(files)} frames, {len(groups)} stretches, {len(keys)} snapshots", flush=True)
    sys.path.insert(0, str(Path.home() / "indic-doc-ocr"))
    from ocr.document import Reader, defaults
    R = Reader(rec=Path.home() / "indic-doc-ocr" / defaults().get("rec", "export/rec_v31o/rec_fp32.onnx"), threads=6)
    res = []
    for i in keys:
        r = R.read(cv2.imread(str(files[i])))
        res.append({"t": round(i * EVERY_S, 1), "file": files[i].name, "sharp": round(sharp[i], 1),
                    "stretch_s": round(len(next(g for g in groups if i in g)) * EVERY_S, 1), "ocr": r["text"]})
        print(res[-1]["t"], res[-1]["ocr"][:100].replace("\n", " | "), flush=True)
    (out / "keyframes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", len(res))


if __name__ == "__main__":
    main()
