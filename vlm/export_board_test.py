"""Write the held-out board test (parquet) as a normal test set folder: data/eval/board_test/{images, gt.json, meta.json}."""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
src, name = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("data/board/test", "board_test")
out = ROOT / "data/eval" / name
(out / "images").mkdir(parents=True, exist_ok=True)
df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(ROOT / src / "*.parquet"))))
gt = []
keep = sys.argv[3] if len(sys.argv) > 3 else "all"  # all | nonempty | empty
if keep != "all":
    df = df[[(not t.strip()) == (keep == "empty") for t in df.text]]
for i, r in enumerate(df.itertuples()):
    (out / "images" / f"{i:04d}.jpg").write_bytes(r.jpg)
    gt.append(r.text)
(out / "gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
(out / "meta.json").write_text(json.dumps({"kind": "block", "source": f"vlm.boardsynth --test (held-out fonts and corpus lines): {src}",
                                           "licence": "ours (OFL fonts, Wikipedia text)", "n": len(gt)}))
print(len(gt))
