"""Time of every pipeline step for one lesson (from scripts/lesson_timed.sh) as a table.

  python lens/latency.py LESSON_DIR      -> markdown table on stdout
Real-time factor = step time / lesson length (0.10 = a 60 min lesson takes 6 min for this step).
"""
import json
import sys
from pathlib import Path

o = Path(sys.argv[1])
dur = float(json.loads((o / "probe.json").read_text())["format"]["duration"])
steps = [json.loads(l.replace('": .', '": 0.')) for l in open(o / "latency.jsonl")]  # bc writes .08


def detail(name):
    try:
        if name.startswith("speech"):
            t = json.loads((o / "transcript.timing.json").read_text())
            n = len(json.loads((o / "transcript.json").read_text()))
            return (f"{n} sentences; models load {t['load']} s, speech finding {t['vad']} s, "
                    f"language choice {t['language']} s, decoding {t['decode']} s")
        if name.startswith("board tracker"):
            e = json.loads((o / "board" / "events.json").read_text())
            st = json.loads((o / "board" / "states.json").read_text())["states"]
            return (f"{e['frames']} frames (2/s), person model {e['person_s']} s; {len(st)} board states, "
                    f"{sum(x['type'] == 'write' for x in e['events'])} writes, {sum(x['type'] == 'erase' for x in e['events'])} erases")
        if name.startswith("OCR/VLM"):
            a = json.loads((o / "board" / "agree_ft_v3h.json").read_text())
            return f"{a['text agreement %']}% of the text read the same by both"
        if name.startswith("OCR"):
            f = "ocr_ours_rec_v37o.json" if "3.7" in name else "ocr_ours.json"
            r = json.loads((o / "board" / f).read_text())
            return f"{len(r)} boards, {sum(x['s'] for x in r) / max(1, len(r)):.1f} s per board (without model load)"
        if name.startswith("VLM"):
            r = json.loads((o / "board" / "vlm_ft_v3h.json").read_text())
            return f"{len(r)} boards, {sum(x['s'] for x in r) / max(1, len(r)):.1f} s per board (without model load)"
    except Exception as ex:  # a missing file only removes the detail
        return f"({type(ex).__name__})"
    return ""


print(f"Lesson: {o.name}, {dur / 60:.1f} min of video. One server: RTX 3080 (VLM, person model), 32 CPU threads.\n")
print("| step | seconds | real-time factor | details |\n|---|---|---|---|")
tot = 0.0
for s in steps:
    tot += s["s"]
    print(f"| {s['step']}{'' if s['ok'] else ' (FAILED)'} | {s['s']:.0f} | {s['s'] / dur:.3f} | {detail(s['step'])} |")
print(f"| **all, one after another** | **{tot:.0f}** | **{tot / dur:.3f}** | {tot / 60:.1f} min for a {dur / 60:.0f} min lesson |")
