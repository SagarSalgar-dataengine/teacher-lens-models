"""Print the repo id of the lowest-scoring fully tested model (mean chrF++ over all sets); exit 1 if none.
The two best are never offered, so the likely fine-tuning bases always stay on disk."""
import json
import statistics
import sys
from pathlib import Path

TL = Path(__file__).resolve().parent.parent
res = json.loads((TL / "runs/VLM_BENCH.json").read_text()) if (TL / "runs/VLM_BENCH.json").exists() else {}
models = dict(l.split() for l in (TL / "runs/models.txt").read_text().splitlines() if l.strip()) \
    if (TL / "runs/models.txt").exists() else {}
from huggingface_hub import scan_cache_dir
cached = {r.repo_id for r in scan_cache_dir().repos}
mean = {}
for tag, repo in models.items():
    vals = [res[s][tag]["chrf++"] for s in res if tag in res[s]]
    if repo in cached and len(vals) >= 10:
        mean[tag] = statistics.mean(vals)
rank = sorted(mean, key=mean.get)
if len(rank) <= 2:
    sys.exit(1)
print(models[rank[0]])
