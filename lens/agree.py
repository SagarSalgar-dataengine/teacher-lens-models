"""How often our OCR and the VLM read the same thing, and whether that agreement can be trusted.

Both readings are first put in one spelling (vlm/mathform.compare_form: \\times and x-sign, \\frac{a}{b} and a/b
...), so only reading differences count. A line "agrees" when the two readings are >= 98% the same characters.
On test sets with answers it also shows how often an agreed line is actually right: agreement is only useful as
a check if agreed lines are (almost) always correct.

  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/lens/agree.py [--vlm ft_v3h] [--ocr rec_v37o]
  ... agree.py --lesson ~/teacher-lens/runs/lesson_class9_v2 --vlm ft_v3h --ocr_file ocr_ours_rec_v37o.json
"""
import argparse
import difflib
import json
import sys
from pathlib import Path

ROOT = Path.home() / "teacher-lens"
sys.path.insert(0, str(ROOT))
from vlm.mathform import compare_form  # noqa: E402

SETS = ["board_test", "board_text_test_v2", "board_math_test_v2", "board_content_test_v2"]
SAME = 0.98


def norm(t):
    return " ".join(compare_form(str(t)).split())


def lines(t):
    return [norm(l) for l in str(t).splitlines() if norm(l)]


def sim(a, b):
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def best(l, pool):
    return max((sim(l, p) for p in pool), default=0.0)


def covered(v, other):
    """for each line of v: the share of its characters that the other reading also has, in the same order.
    Works when the other reading has no line breaks (test hint files are one line per image)."""
    jv, jo = "\n".join(v), " ".join(other)
    sm = difflib.SequenceMatcher(None, jv, jo, autojunk=False)
    hit = [0] * len(jv)
    for a, _, n in sm.get_matching_blocks():
        for k in range(a, a + n):
            hit[k] = 1
    out, pos = [], 0
    for l in v:
        seg = hit[pos:pos + len(l)]
        out.append(sum(seg) / max(1, len(l)))
        pos += len(l) + 1
    return out


def compare(vlm_text, ocr_text, truth=None):
    """per VLM line: does our OCR read the same characters (>= 98%), and (with answers) is the VLM line right"""
    v, o = lines(vlm_text), lines(ocr_text)
    ag = covered(v, o)
    rt = covered(v, lines(truth)) if truth is not None else None
    out = []
    for k in range(len(v)):
        r = {"agree": ag[k] >= SAME}
        if rt is not None:
            r["right"] = rt[k] >= SAME
        out.append(r)
    return out, sim(" ".join(v), " ".join(o))


def report(rows, page_sims):
    n = len(rows)
    ag = [r for r in rows if r["agree"]]
    s = {"lines": n, "lines agreed %": round(100 * len(ag) / max(1, n), 1),
         "text agreement %": round(100 * sum(page_sims) / max(1, len(page_sims)), 1)}
    if rows and "right" in rows[0]:
        dis = [r for r in rows if not r["agree"]]
        s["right when agreed %"] = round(100 * sum(r["right"] for r in ag) / max(1, len(ag)), 1)
        s["right when not agreed %"] = round(100 * sum(r["right"] for r in dis) / max(1, len(dis)), 1)
        s["right overall %"] = round(100 * sum(r["right"] for r in rows) / max(1, n), 1)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", default="ft_v3h")
    ap.add_argument("--ocr", default="rec_v37o", help="hint files runs/ours_<ocr>_<set>.json ('' = v3.1)")
    ap.add_argument("--lesson", default="")
    ap.add_argument("--ocr_file", default="ocr_ours.json")
    a = ap.parse_args()
    if a.lesson:
        bd = Path(a.lesson) / "board"
        V = {r["file"]: r["text"] for r in json.loads((bd / f"vlm_{a.vlm}.json").read_text())}
        O = {r["file"]: r["text"] for r in json.loads((bd / a.ocr_file).read_text())}
        rows, sims, per = [], [], []
        for f in V:
            r, s = compare(V[f], O.get(f, ""))
            rows += r
            sims.append(s)
            per.append({"file": f, "agree %": round(100 * s, 1), "lines": len(r), "agreed": sum(x["agree"] for x in r)})
        res = {"lesson": a.lesson, "vlm": a.vlm, "ocr": a.ocr_file, **report(rows, sims), "states": per}
        print(json.dumps(res, ensure_ascii=False, indent=1))
        (bd / f"agree_{a.vlm}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        return
    R = ROOT / "runs"
    out = ["| set | lines | lines agreed % | text agreement % | right when agreed % | right when not agreed % | right overall % |",
           "|---|---|---|---|---|---|---|"]
    allrows, allsims = [], []
    for name in SETS:
        pf = R / f"pred_{a.vlm}" / f"{name}.json"
        of = R / (f"ours_{a.ocr}_{name}.json" if a.ocr else f"ours_{name}.json")
        if not pf.exists() or not of.exists():
            continue
        p = json.loads(pf.read_text())
        ocr = json.loads(of.read_text())
        gt = json.loads((ROOT / "data" / "eval" / name / "gt.json").read_text(encoding="utf-8"))
        assert len(ocr) == len(p["hyp"]), (name, len(ocr), len(p["hyp"]))
        rows, sims = [], []
        for i, h, o in zip(p["idx"], p["hyp"], ocr):
            r, s = compare(h, o, gt[i] if isinstance(gt, list) else gt[str(i)])
            rows += r
            sims.append(s)
        allrows += rows
        allsims += sims
        s = report(rows, sims)
        out.append(f"| {name} | " + " | ".join(str(s[k]) for k in list(s)[0:6]) + " |")
    s = report(allrows, allsims)
    out.append("| **all** | " + " | ".join(str(s[k]) for k in list(s)[0:6]) + " |")
    txt = f"VLM {a.vlm} vs our OCR {a.ocr or 'v3.1'} (line agrees = >= 98% same characters, one maths spelling)\n\n" + "\n".join(out)
    print(txt)
    (R / f"AGREE_{a.vlm}_{a.ocr or 'v31'}.md").write_text(txt + "\n")


if __name__ == "__main__":
    main()
