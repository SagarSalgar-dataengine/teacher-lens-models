"""Lesson timeline: for each stable board state, what was on the board (VLM) and what was said meanwhile (ASR).

  python lens/report.py OUTDIR --vlm TAG      -> OUTDIR/TIMELINE.md
"""
import argparse
import json
import re
from pathlib import Path


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def tidy_board(t):
    t = re.sub(r"\$+", "", t)
    lines, out = [l.strip() for l in t.splitlines() if l.strip()], []
    for l in lines:  # a model stuck in a loop repeats a line: keep it once
        if not out or l != out[-1]:
            out.append(l)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--vlm", required=True)
    a = ap.parse_args()
    o = Path(a.outdir)
    asr = json.loads((o / "transcript.json").read_text(encoding="utf-8"))
    board = json.loads((o / f"board/vlm_{a.vlm}.json").read_text(encoding="utf-8"))
    speech_s = sum(u["end"] - u["start"] for u in asr)
    langs = {}
    for u in asr:
        langs[u["lang"]] = langs.get(u["lang"], 0) + u["end"] - u["start"]
    L = [f"# Lesson timeline: {o.name}", "",
         f"- Speech: {speech_s / 60:.1f} min in {len(asr)} sentences; language by sentence: " +
         ", ".join(f"{k} {v / 60:.1f} min" for k, v in sorted(langs.items(), key=lambda x: -x[1])),
         f"- Board: {len(board)} stable states read by VLM `{a.vlm}` (teacher removed by a per-pixel median over 24 s)",
         "- Machine output, not checked by a person yet.", ""]
    prev_end = 0
    for b in board:
        L.append(f"## {mmss(b['t_from'])} - {mmss(b['t_to'])}  ({b['file']})")
        L.append("")
        L.append("**Board:**")
        L += [f"    {l}" for l in tidy_board(b["text"])] or ["    (nothing read)"]
        L.append("")
        said = [u for u in asr if prev_end <= u["start"] < b["t_to"]]
        L.append(f"**Said ({mmss(prev_end)} - {mmss(b['t_to'])}):**")
        L += [f"- `{mmss(u['start'])}` [{u['lang']}] {u['text']}" for u in said if u["text"]]
        L.append("")
        prev_end = b["t_to"]
    rest = [u for u in asr if u["start"] >= prev_end]
    if rest:
        L.append(f"## {mmss(prev_end)} - end (no new board state)")
        L += [f"- `{mmss(u['start'])}` [{u['lang']}] {u['text']}" for u in rest if u["text"]]
    (o / "TIMELINE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
