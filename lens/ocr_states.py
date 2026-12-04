"""Our OCR (full document reader, current settings) on the stable board states of a lesson, same states as the VLM.

  cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 .venv/bin/python ~/teacher-lens/lens/ocr_states.py OUTDIR
-> OUTDIR/board/ocr_ours.json [{"file", "t_from", "t_to", "text", "s"}]   (line breaks kept)
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from ocr.document import Reader, defaults


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--min_s", type=float, default=10)
    ap.add_argument("--rec", default="", help="line reader (relative to the OCR project); default = its settings")
    ap.add_argument("--name", default="ocr_ours.json", help="output file in OUTDIR/board")
    a = ap.parse_args()
    bd = Path(a.outdir) / "board"
    states = [s for s in json.loads((bd / "states.json").read_text())["states"] if s["t_to"] - s["t_from"] >= a.min_s]
    R = Reader(rec=Path.home() / "indic-doc-ocr" / (a.rec or defaults().get("rec", "export/rec_v31o/rec_fp32.onnx")), threads=8)
    res = []
    for s in states:
        t0 = time.time()
        text = R.read(cv2.imread(str(bd / s["file"])))["text"]
        res.append({**s, "text": "\n".join(l.strip() for l in text.splitlines() if l.strip()),
                    "s": round(time.time() - t0, 1)})
        print(f"--- {s['file']}\n{res[-1]['text']}", flush=True)
    (bd / a.name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
