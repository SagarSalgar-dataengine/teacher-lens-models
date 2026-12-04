import sys, json, collections, time, traceback
sys.path.insert(0, "/home/sagar/teacher-lens")
from vlm import boardsynth as B
from vlm import boardlayout as L
from lens.mathcheck import check_board
B._init(0, False)
t0 = time.time()
rows, errs = [], collections.Counter()
for i in range(120):
    try:
        r = L.make(i)
    except Exception as e:
        errs[f"{type(e).__name__}: {e}"] += 1
        if sum(errs.values()) == 1:
            traceback.print_exc()
        continue
    if r is not None:
        rows.append(r)
print(f"{len(rows)} boards in {time.time() - t0:.0f}s, errors {dict(errs)}")
empty = sum(not r["text"].strip() for r in rows)
date_only = sum(bool(r["text"].strip()) and len(r["text"].splitlines()) == 1 and ("Date" in r["text"] or "दिनांक" in r["text"] or "DATE" in r["text"]) for r in rows)
print("empty:", empty, "date only:", date_only, "lines per board:", round(sum(len(r["text"].splitlines()) for r in rows) / max(1, len(rows)), 1))
tot = collections.Counter()
bad = []
for r in rows:
    for x in check_board(r["text"]):
        tot[x["status"]] += 1
        if x["status"] == "inconsistent":
            bad.append(x["eq"])
print("maths check of the generated answers:", dict(tot), "examples broken:", bad[:8])
for r in rows[:4]:
    print("-----", r["lang"]); print(r["text"])
import os
os.makedirs("/home/sagar/teacher-lens/runs/layout_samples", exist_ok=True)
for k, r in enumerate(rows[:12]):
    open(f"/home/sagar/teacher-lens/runs/layout_samples/{k:02d}.jpg", "wb").write(r["jpg"])
    open(f"/home/sagar/teacher-lens/runs/layout_samples/{k:02d}.txt", "w").write(r["text"])
