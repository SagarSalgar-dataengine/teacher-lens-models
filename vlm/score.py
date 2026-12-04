"""Score every VLM's predictions and our OCR on the same images with the OCR project's scorer (chrF++, CER).

  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/vlm/score.py [--ours base]
Writes ~/teacher-lens/runs/VLM_BENCH.md and VLM_BENCH.json.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

from eval.suite import load_set as ocr_load_set, nfc, score

TL = Path.home() / "teacher-lens"
OCR = Path.home() / "indic-doc-ocr"
HAND = {"him_handwriting", "iiit_hw_test", "marathi_hw_test", "board_test", "board_math_test", "board_content_test"}


def load_set(name):
    d = TL / "data/eval" / name
    if not d.exists():
        return ocr_load_set(name)
    return None, [nfc(x) for x in json.loads((d / "gt.json").read_text(encoding="utf-8"))], json.loads((d / "meta.json").read_text())


def clean(h, kind):
    h = re.sub(r"^```[a-z]*\n?|\n?```$", "", h.strip())  # some models wrap the answer in a code block
    h = re.sub(r"\$+|\\\(|\\\)|\\\[|\\\]", "", h)  # math delimiters ($...$, \(...\)) are not content
    return " ".join(h.split()) if kind == "block" else h.strip()


def _runs(text):
    ls = [l.strip() for l in text.splitlines() if l.strip()]
    best, k = 1, 1
    for a, b in zip(ls, ls[1:]):
        k = k + 1 if a == b else 1
        best = max(best, k)
    return best


def loops(hyps, refs):
    """how many outputs repeat one line 3+ times in a row where the answer does not (a decoding loop)"""
    return sum(_runs(h) >= 3 and _runs(r) < 3 for h, r in zip(hyps, refs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="base", help="tag of our OCR suite run (runs/suite_<tag>_<set>.json)")
    args = ap.parse_args()
    tags = sorted(p.name[5:] for p in (TL / "runs").glob("pred_*") if p.is_dir())
    res = {}  # set -> engine -> scores
    for tag in tags:
        for f in sorted((TL / f"runs/pred_{tag}").glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            name = f.stem
            if name.endswith("_empty_test"):
                continue  # scored by lens/empty_score.py (answer "": did the model invent text?)
            _, refs, meta = load_set(name)
            r = [refs[i] for i in d["idx"]]
            if len(d["hyp"]) != len(r):
                continue
            res.setdefault(name, {})[tag] = {**score([clean(h, d["kind"]) for h in d["hyp"]], r),
                                             "s": d["s_per_image"], "loops": loops(d["hyp"], r)}
            ours = OCR / f"runs/suite_{args.ours}_{name}.json"
            if not ours.exists():
                ours = TL / (f"runs/ours_{name}.json" if args.ours == "base" else f"runs/ours_{args.ours}_{name}.json")
            if ours.exists() and "ours" not in res[name]:
                oh = json.loads(ours.read_text(encoding="utf-8"))
                res[name]["ours"] = {**score([oh[i] for i in d["idx"]], r), "s": None}
    eng = ["ours"] + tags
    L = ["# VLM reading test (zero-shot), chrF++ on the same sampled images (higher is better)", "",
         "| Set | n | " + " | ".join(eng) + " |", "|---|---|" + "---|" * len(eng)]
    for name in sorted(res):
        row = res[name]
        best = max(v["chrf++"] for v in row.values())
        n = next(iter(row.values()))["n"]
        cells = []
        for e in eng:
            v = row.get(e)
            cells.append("" if v is None else (f"**{v['chrf++']:.1f}**" if v["chrf++"] == best else f"{v['chrf++']:.1f}"))
        L.append(f"| {name}{' (handwriting)' if name in HAND else ''} | {n} | " + " | ".join(cells) + " |")
    for label, pick in (("mean, all sets", lambda s: True), ("mean, handwriting", lambda s: s in HAND),
                        ("mean, printed", lambda s: s not in HAND)):
        cells = []
        for e in eng:
            vals = [res[s][e]["chrf++"] for s in res if pick(s) and e in res[s]]
            full = all(e in res[s] for s in res if pick(s))
            cells.append(f"{statistics.mean(vals):.1f}" + ("" if full else "*") if vals else "")
        L.append(f"| **{label}** | | " + " | ".join(cells) + " |")
    L += ["", "Seconds per image (RTX 3080, 4-bit unless the tag says bf16):", "",
          "| Set | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name in sorted(res):
        L.append(f"| {name} | " + " | ".join(f"{res[name][t]['s']:.2f}" if t in res[name] else "" for t in tags) + " |")
    L += ["", "Repetition loops (outputs where one line comes 3+ times in a row but not in the answer), of n:", "",
          "| Set | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
    for name in sorted(res):
        L.append(f"| {name} | " + " | ".join(str(res[name][t].get("loops", "")) if t in res[name] else "" for t in tags) + " |")
    L += ["", "\\* = not every set measured yet"]
    (TL / "runs/VLM_BENCH.md").write_text("\n".join(L) + "\n")
    (TL / "runs/VLM_BENCH.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
