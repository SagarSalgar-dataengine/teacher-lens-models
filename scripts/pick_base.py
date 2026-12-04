"""Pick the fine-tuning base from the bake-off: the best mean chrF++ over all sets among models that can be
fine-tuned on our 10 GB GPU and whose chat format the trainer knows (vlm/train.py MARKERS).
Prints: TAG REPO QUANT"""
import json
import statistics
from pathlib import Path

TL = Path(__file__).resolve().parent.parent
TRAINABLE = {"q35_2b": ("Qwen/Qwen3.5-2B", "bf16"), "q35_4b": ("Qwen/Qwen3.5-4B", "4bit"),
             "q3vl_4b": ("Qwen/Qwen3-VL-4B-Instruct", "4bit"),
             "g4_e2b": ("unsloth/gemma-4-E2B-it-unsloth-bnb-4bit", "4bit")}
res = json.loads((TL / "runs/VLM_BENCH.json").read_text())
measured = [t for t in TRAINABLE if any(t in res[s] for s in res)]
sets = [s for s in res if all(t in res[s] for t in measured)]  # only sets every candidate was tested on
mean = {t: statistics.mean(res[s][t]["chrf++"] for s in sets) for t in measured}
best = max(mean, key=mean.get)
print(best, *TRAINABLE[best])
