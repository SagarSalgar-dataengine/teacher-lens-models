"""Our OCR (the full document reader, current settings) on a Teacher Lens test set -> runs/ours_<set>.json
  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/vlm/ours_on.py board_test"""
import json
import sys
from pathlib import Path

import cv2

from ocr.document import Reader, defaults

TL = Path.home() / "teacher-lens"
name = sys.argv[1]
rec = sys.argv[2] if len(sys.argv) > 2 else defaults().get("rec", "export/rec_v31o/rec_fp32.onnx")  # optional: reader
tag = sys.argv[3] if len(sys.argv) > 3 else ""                                                         # optional: tag
d = TL / "data/eval" / name
paths = sorted(p for p in (d / "images").iterdir() if p.suffix in (".png", ".jpg"))
R = Reader(rec=Path.home() / "indic-doc-ocr" / rec, threads=8)
hyps = [" ".join(R.read(cv2.imread(str(p)))["text"].split()) for p in paths]
(TL / f"runs/ours_{tag + '_' if tag else ''}{name}.json").write_text(json.dumps(hyps, ensure_ascii=False), encoding="utf-8")
print(name, len(hyps))
