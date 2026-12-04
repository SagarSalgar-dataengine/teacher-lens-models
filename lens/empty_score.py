"""Empty boards: the right answer is "" (nothing written, only smudges of old writing). chrF cannot score that,
so this counts how often a reader correctly writes nothing, and how much text it invents when it does not.

  python lens/empty_score.py [TAG ...]      (default: every runs/pred_*/board_empty_test.json)
"""
import json
import sys
from pathlib import Path

R = Path.home() / "teacher-lens/runs"
tags = sys.argv[1:] or sorted(p.parent.name[5:] for p in R.glob("pred_*/board_empty_test.json"))
lines = ["| reader | boards | wrote nothing | invented characters (mean) | example invented text |", "|---|---|---|---|---|"]
for t in tags:
    f = R / f"pred_{t}/board_empty_test.json"
    if not f.exists():
        continue
    h = json.loads(f.read_text(encoding="utf-8"))["hyp"]
    n = [len("".join(x.split())) for x in h]
    ok = sum(k <= 2 for k in n)  # a stray dot or dash is not invented text
    ex = next((x for x, k in zip(h, n) if k > 2), "")
    lines.append(f"| {t} | {len(h)} | {ok} ({100 * ok / max(1, len(h)):.0f}%) | {sum(n) / max(1, len(n)):.1f} | "
                 f"{' '.join(ex.split())[:60]} |")
out = "\n".join(lines)
print(out)
(R / "EMPTY_BOARDS.md").write_text(out + "\n")
