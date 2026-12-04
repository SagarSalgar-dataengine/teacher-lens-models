"""Table of board tracker v1 vs v2 on the synthetic lessons (runs/board_eval/s*_v*.json) -> runs/board_eval/TABLE.md"""
import glob
import json
from pathlib import Path

import numpy as np

R = Path.home() / "teacher-lens" / "runs" / "board_eval"
rows = []
for v in ("v1", "v2"):
    fs = sorted(glob.glob(str(R / f"s*_{v}.json")))
    st = [x for f in fs for x in json.load(open(f))["states"]]
    ok = [x for x in st if not x.get("missed")]
    m = lambda k: np.mean([x[k] for x in ok]) if ok else float("nan")
    r = {"tracker": v, "lessons": len(fs), "states found": f"{len(ok)}/{len(st)}", "chalk found %": f"{100 * m('chalk_found'):.1f}",
         "chalk clean %": f"{100 * m('chalk_clean'):.1f}", "teacher/ghost px %": f"{100 * m('ghost'):.2f}",
         "OCR vs clean board": f"{m('ocr_vs_clean'):.1f}"}
    ev = [json.load(open(f)).get("events") for f in fs]
    ev = [e for e in ev if e]
    if ev:
        s = lambda k: sum(e[k] for e in ev)
        r.update({"lines found": f"{s('lines_found')}/{s('lines')}", "write events on a line": f"{s('write_events_on_a_line')}/{s('write_events')}",
                  "order right %": f"{100 * np.mean([e['order_ok'] for e in ev]):.0f}", "quick writing found": f"{s('quick_found')}/{s('quick_lines')}",
                  "erases found": f"{s('erases_found')}/{s('erases')}", "false erases": s("false_erases"),
                  "false erases at light change": s("false_erases_at_light_change"),
                  "s per min of video": f"{60 * s('seconds') / (s('frames') / 2):.1f}"})
    rows.append(r)
keys = list(dict.fromkeys(k for r in rows for k in r))
out = "| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n"
out += "\n".join("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows)
print(out)
(R / "TABLE.md").write_text(out + "\n")
