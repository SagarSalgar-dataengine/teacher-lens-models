"""Score a board tracker on synthetic lessons (lens/synth_lesson.py): are the board states clean and complete, is
every piece of writing and every erase found, in the right order, and is a light change never taken for an erase.

  cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/lens/board_score.py SYNTH_DIR TRACK_DIR [--ocr]
TRACK_DIR has states.json (+ events.json for v2).
Board states: for each true state (the board just before an erase, and at the end) the tracker's state closest in
time is compared with the clean board: chalk found / missed (2 px tolerance), "ghost" = pixels that differ
strongly from the clean board away from the chalk (a teacher painted in), and with --ocr our OCR reads both.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.board2 import chalk  # noqa: E402


def align(gt_box, tr_box):
    """the overlap of the true board and the tracker's board, as slices into each"""
    gx, gy, gw, gh = gt_box
    tx, ty, tw, th = tr_box
    x0, y0, x1, y1 = max(gx, tx), max(gy, ty), min(gx + gw, tx + tw), min(gy + gh, ty + th)
    return (slice(y0 - gy, y1 - gy), slice(x0 - gx, x1 - gx)), (slice(y0 - ty, y1 - ty), slice(x0 - tx, x1 - tx))


def state_quality(gt_img, tr_img, sg, st):
    a, b = gt_img[sg].astype(np.float32), tr_img[st].astype(np.float32)
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    a, b = a[:h, :w], b[:h, :w]
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ia, ib = chalk(ga), chalk(gb)
    k = np.ones((5, 5), np.uint8)
    da, db = cv2.dilate(ia.astype(np.uint8), k).astype(bool), cv2.dilate(ib.astype(np.uint8), k).astype(bool)
    rec = (ia & db).sum() / max(1, ia.sum())
    prec = (ib & da).sum() / max(1, ib.sum())
    # a ghost: a strong difference away from the true chalk; light level differences are removed first
    scale = np.median(ga[~da]) / max(1.0, np.median(gb[~da]))
    ghost = (np.abs(gb * scale - ga) > 45) & ~cv2.dilate(da.astype(np.uint8), k).astype(bool)
    ghost = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return {"chalk_found": round(float(rec), 3), "chalk_clean": round(float(prec), 3), "ghost": round(float(ghost.mean()), 4)}


def overlap(a, b):
    """shared area as a share of the smaller box"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy / max(1, min(aw * ah, bw * bh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("synth")
    ap.add_argument("track")
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    sd, td = Path(a.synth), Path(a.track)
    gt = json.loads((sd / "gt.json").read_text())
    tr = json.loads((td / "states.json").read_text())
    tbox = tr["box"]
    if "width" not in tr:  # v1 (lens/board.py) stores the box before its 6 px inner margin
        tbox = [tbox[0] + 6, tbox[1] + 6, tbox[2] - 12, tbox[3] - 12]
    sg, st = align(gt["box"], tbox)
    R = None
    if a.ocr:
        from eval.suite import score as chrf
        from ocr.document import Reader, defaults
        R = Reader(rec=Path.home() / "indic-doc-ocr" / defaults().get("rec", "export/rec_v31o/rec_fp32.onnx"), threads=8)
    out = {"states": [], "n_states_tracker": len(tr["states"])}
    prev = -1e9
    for s in gt["states"]:
        cand = [x for x in tr["states"] if prev - 2 <= x["t_to"] <= s["t"] + 4]
        prev = s["t"]
        r = {"t": s["t"]}
        if not cand:
            r["missed"] = True
            out["states"].append(r)
            continue
        best = min(cand, key=lambda x: abs(x["t_to"] - s["t"]))
        gimg, timg = cv2.imread(str(sd / s["file"])), cv2.imread(str(td / best["file"]))
        r.update({"tracker_t": best["t_to"], **state_quality(gimg, timg, sg, st)})
        if R is not None:
            hyp = "\n".join(l.strip() for l in R.read(timg[st])["text"].splitlines() if l.strip())
            ref = "\n".join(l.strip() for l in R.read(gimg[sg])["text"].splitlines() if l.strip())
            r["ocr_vs_clean"] = round(chrf([hyp], [ref])["chrf++"], 1)   # our OCR on tracker board vs on clean board
            r["ocr_vs_truth"] = round(chrf([hyp], [s["text"]])["chrf++"], 1)
        out["states"].append(r)
    ev_f = td / "events.json"
    if ev_f.exists():
        ev = json.loads(ev_f.read_text())
        dx, dy = gt["box"][0] - tbox[0], gt["box"][1] - tbox[1]
        to_tr = lambda b: [b[0] + dx, b[1] + dy, b[2], b[3]]
        writes = [e for e in ev["events"] if e["type"] == "write"]
        erases = [e for e in ev["events"] if e["type"] == "erase"]
        lines = [L for L in gt["lines"] if L["t_start"] is not None]
        found, used, order = {}, set(), []
        for L in lines:
            lb = to_tr(L["box"])
            # an event for this line: on it, at its time, and not two lines merged into one (height <= 1.6 lines)
            m = [e for e in writes if overlap(lb, e["box"]) > 0.3 and L["t_start"] - 3 <= e["t_start"] <= L["t_end"] + 6
                 and e["box"][3] <= 1.6 * lb[3] + 6]
            if m:
                found[L["id"]] = min(e["order"] for e in m)
                used.update(e["order"] for e in m)
        ok_pairs = tot = 0
        ids = [L["id"] for L in sorted(lines, key=lambda L: L["t_start"]) if L["id"] in found]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                tot += 1
                ok_pairs += found[ids[i]] < found[ids[j]]
        quick = [L["id"] for L in lines if L["t_erase"] is not None and L["t_erase"] - L["t_end"] < 12]
        e_found, e_used = 0, set()
        for E in gt["erases"]:
            boxes = [to_tr(gt["lines"][i]["box"]) for i in E["lines"]]
            m = [e for e in erases if E["t_start"] - 2 <= e["t_start"] <= E["t_end"] + 6
                 and any(overlap(b, e["box"]) > 0.2 for b in boxes)]
            e_found += bool(m)
            e_used.update(e["order"] for e in m)
        false_e = [e for e in erases if e["order"] not in e_used]
        at_light = [e for e in false_e if any(abs(e["t_start"] - t) < 6 for t in gt["lights"])]
        out["events"] = {
            "lines": len(lines), "lines_found": len(found), "write_events": len(writes),
            "write_events_on_a_line": sum(e["order"] in used for e in writes),
            "order_ok": round(ok_pairs / max(1, tot), 3),
            "quick_lines": len(quick), "quick_found": sum(q in found for q in quick),
            "erases": len(gt["erases"]), "erases_found": e_found, "false_erases": len(false_e),
            "false_erases_at_light_change": len(at_light), "light_changes_seen": len(ev.get("light_changes", [])),
            "seconds": ev.get("seconds"), "frames": ev.get("frames")}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
