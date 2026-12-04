"""Lesson dashboard: what our OCR, each VLM version and speech-to-text found in one recorded lesson, plus the
test scores behind each component. A static page, served only on the server (127.0.0.1): the recording shows
students, so nothing from it leaves our machine.

  python3 lens/dashboard.py OUTDIR      -> OUTDIR/dashboard/index.html (+ img/, audio/)
Every reader found in OUTDIR/board (ocr_ours.json, vlm_<tag>.json) becomes a column; re-run after new results.
"""
import argparse
import difflib
import html
import json
import re
import shutil
import statistics
import subprocess
from pathlib import Path

H = Path.home()


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def esc(t):
    return html.escape(str(t))


def norm(t):  # for agreement only: drop math delimiters / spacing so format differences do not count
    t = re.sub(r"\$+|\\[()\[\]]", "", t)
    return " ".join(t.split())


def tidy(t):
    out = []
    for l in (l.strip() for l in re.sub(r"\$+", "", t).splitlines()):
        if l and (not out or l != out[-1]):  # a looping model repeats a line: keep it once
            out.append(l)
    return out


def reader_name(tag, rows):
    if tag == "ocr_ours":
        return "Our OCR"
    r = rows[0] if rows else {}
    base = (r.get("model") or tag).split("/")[-1]
    if r.get("adapter"):
        base += f" fine-tuned ({Path(r['adapter']).parent.name})"
    elif tag.startswith("ft_"):
        base = f"{tag} (fine-tuned)"
    if r.get("hint"):
        base += " + OCR hint"
    return base if r else tag


# ---------------- small inline SVG charts (no external libraries: the page works offline) ----------------
def bars(vals, labels, unit, w=640, h=170):
    if not vals:
        return ""
    mx = max(vals) or 1
    bw = (w - 40) / len(vals)
    g = [f'<svg viewBox="0 0 {w} {h + 30}" class="chart" role="img" aria-label="bar chart">']
    for i, v in enumerate(vals):
        bh = (h - 20) * v / mx
        x = 30 + i * bw
        g.append(f'<rect x="{x + 2:.1f}" y="{h - bh:.1f}" width="{bw - 4:.1f}" height="{bh:.1f}" rx="2" class="bar">'
                 f'<title>{esc(labels[i])}: {v:.0f} {unit}</title></rect>')
        if len(vals) <= 16 or i % 2 == 0:
            g.append(f'<text x="{x + bw / 2:.1f}" y="{h + 16}" class="ax" text-anchor="middle">{esc(labels[i])}</text>')
    g.append(f'<text x="2" y="12" class="ax">{mx:.0f}</text><line x1="28" y1="{h}" x2="{w}" y2="{h}" class="axis"/></svg>')
    return "".join(g)


def line(points, dur, w=640, h=150, marks=()):
    if not points:
        return ""
    my = max(p[1] for p in points) or 1
    X = lambda t: 30 + (w - 40) * t / dur
    Y = lambda v: h - (h - 20) * v / my
    path = " ".join(f"{'M' if i == 0 else 'L'}{X(t):.1f},{Y(v):.1f}" for i, (t, v) in enumerate(points))
    g = [f'<svg viewBox="0 0 {w} {h + 30}" class="chart" role="img" aria-label="line chart">',
         f'<path d="{path}" class="ln"/>']
    for t, lab in marks:
        g.append(f'<line x1="{X(t):.1f}" y1="10" x2="{X(t):.1f}" y2="{h}" class="mark"><title>{esc(lab)}</title></line>')
    for k in range(0, int(dur) + 1, 300):
        g.append(f'<text x="{X(k):.1f}" y="{h + 16}" class="ax" text-anchor="middle">{k // 60}m</text>')
    g.append(f'<line x1="28" y1="{h}" x2="{w}" y2="{h}" class="axis"/></svg>')
    return "".join(g)


def lang_strip(asr, dur, w=640, h=26):
    g = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="language over time">',
         f'<rect x="0" y="0" width="{w}" height="{h}" class="quiet"/>']
    for u in asr:
        x, ww = w * u["start"] / dur, max(1, w * (u["end"] - u["start"]) / dur)
        g.append(f'<rect x="{x:.1f}" y="0" width="{ww:.1f}" height="{h}" class="l-{u["lang"]}">'
                 f'<title>{mmss(u["start"])} [{u["lang"]}] {esc(u["text"][:80])}</title></rect>')
    return "".join(g) + "</svg>"


# ---------------- data ----------------
def load_readers(bd):
    R = {}
    if (bd / "ocr_ours.json").exists():
        R["ocr_ours"] = json.loads((bd / "ocr_ours.json").read_text(encoding="utf-8"))
    for p in sorted(bd.glob("vlm_*.json"), key=lambda p: p.stat().st_mtime):
        R[p.stem[4:]] = json.loads(p.read_text(encoding="utf-8"))
    return R


def asr_scores(path):
    best = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("decoding") != "rnnt" or (r["set"].startswith("_") and r["set"] != "_svarah600") or r["set"].startswith("dev"):
            continue
        best[(r["model"], r["set"])] = r  # later lines are re-measurements: keep the latest
    return list(best.values())


def clips(audio, asr, out):
    out.mkdir(parents=True, exist_ok=True)
    for i, u in enumerate(asr):
        f = out / f"u{i:03d}.mp3"
        if not f.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-ss", f"{u['start']:.2f}", "-to",
                            f"{u['end']:.2f}", "-i", str(audio), "-ac", "1", "-b:a", "48k", str(f)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--bench", default=str(H / "teacher-lens/runs/VLM_BENCH.json"))
    ap.add_argument("--asr_scores", default=str(H / "indic-asr/runs/eval/summary.jsonl"))
    ap.add_argument("--out", default="dashboard", help="folder inside OUTDIR (the showcased one is a frozen copy)")
    a = ap.parse_args()
    o = Path(a.outdir)
    D = o / a.out
    (D / "img").mkdir(parents=True, exist_ok=True)
    asr = json.loads((o / "transcript.json").read_text(encoding="utf-8"))
    dur = float(json.loads((o / "probe.json").read_text())["format"]["duration"])
    allstates = json.loads((o / "board/states.json").read_text())["states"]
    R = load_readers(o / "board")
    names = {t: reader_name(t, rows) for t, rows in R.items()}
    clips(o / "audio.wav", asr, D / "audio")

    # ---- speech observations ----
    speech = sum(u["end"] - u["start"] for u in asr)
    words = [len(u["text"].split()) for u in asr]
    langs = {}
    for u in asr:
        langs[u["lang"]] = langs.get(u["lang"], 0) + u["end"] - u["start"]
    win = 300
    wpm = []
    for k in range(0, int(dur), win):
        n = sum(w for u, w in zip(asr, words) if k <= u["start"] < k + win)
        span = min(win, dur - k)
        wpm.append(n / (span / 60))
    gaps = sorted(((b["start"] - a_["end"], a_["end"], b["start"]) for a_, b in zip(asr, asr[1:])), reverse=True)
    conf = [u["conf"][u["lang"]] for u in asr]
    low_c = statistics.quantiles(conf, n=10)[0] if len(conf) >= 10 else 0  # weakest 10% of sentences
    ink = [(s["t_from"], s["ink"]) for s in allstates]
    drops = [s2["t_from"] for s1, s2 in zip(allstates, allstates[1:]) if s2["ink"] < 0.85 * s1["ink"]]
    erases = []  # one erase spans several board-state cuts a few seconds apart: count it once
    for t in drops:
        if not erases or t - erases[-1][-1] > 30:
            erases.append([t])
        else:
            erases[-1].append(t)
    erases = [e[0] for e in erases]
    evf = o / "board" / "events.json"
    events = json.loads(evf.read_text())["events"] if evf.exists() else []  # board tracker v2: writing / erasing
    if events:
        erases = [e["t_start"] for e in events if e["type"] == "erase" and e["px"] >= 300]

    def ink_at(t):
        v = [s["ink"] for s in allstates if s["t_from"] <= t]
        return v[-1] if v else 0

    quiet = []
    for g, t0, t1 in gaps[:6]:
        if g < 15:
            break
        d_ink = ink_at(t1) - ink_at(t0)
        quiet.append((t0, t1, g, d_ink))

    # ---- board observations ----
    vlm_tags = [t for t in R if t != "ocr_ours"]
    main_tag = vlm_tags[-1] if vlm_tags else None  # newest VLM reading
    stable = R[main_tag] if main_tag else next(iter(R.values()), [])
    math_lines = sum(1 for b in stable for l in tidy(b["text"]) if re.search(r"[=^]|\\frac|\\sqrt", l))
    all_lines = sum(len(tidy(b["text"])) for b in stable)
    agree = {}
    if "ocr_ours" in R and main_tag:
        by = {b["file"]: b["text"] for b in R["ocr_ours"]}
        agree = {b["file"]: difflib.SequenceMatcher(None, norm(by.get(b["file"], "")), norm(b["text"])).ratio()
                 for b in R[main_tag]}

    # ---- page ----
    P = []
    P.append(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Teacher Lens</title><style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e3e2dd;--acc:#2f6f5e;--acc2:#b5642a;--warn:#a33b2b;
--hi:#2f6f5e;--mr:#b5642a;--en:#4a62a8;--quiet:#ecebe6}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151614;--card:#1f201e;--ink:#ecebe6;--mute:#a09f98;
--line:#33342f;--acc:#6cbfa6;--acc2:#e09a62;--warn:#e07b69;--hi:#6cbfa6;--mr:#e09a62;--en:#8fa4e3;--quiet:#2a2b28}}}}
:root[data-theme="dark"]{{--bg:#151614;--card:#1f201e;--ink:#ecebe6;--mute:#a09f98;--line:#33342f;--acc:#6cbfa6;--acc2:#e09a62;
--warn:#e07b69;--hi:#6cbfa6;--mr:#e09a62;--en:#8fa4e3;--quiet:#2a2b28}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Noto Sans Devanagari",sans-serif}}
header{{padding:20px 16px 8px;max-width:1200px;margin:auto}}h1{{font-size:22px;margin:0}}h2{{font-size:18px;margin:28px 0 10px}}
.sub{{color:var(--mute);font-size:13px}}main{{max-width:1200px;margin:auto;padding:0 16px 60px}}
nav{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:2}}
nav div{{max-width:1200px;margin:auto;padding:8px 16px;display:flex;gap:18px;overflow-x:auto}}nav a{{color:var(--acc);text-decoration:none;white-space:nowrap}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}}
.k{{font-size:24px;font-weight:600}}.kl{{color:var(--mute);font-size:12px}}
.chart{{width:100%;height:auto}}.bar{{fill:var(--acc)}}.ln{{fill:none;stroke:var(--acc);stroke-width:2}}
.mark{{stroke:var(--warn);stroke-dasharray:3 3}}.ax{{fill:var(--mute);font-size:11px}}.axis{{stroke:var(--line)}}
.quiet{{fill:var(--quiet)}}.l-hi{{fill:var(--hi)}}.l-mr{{fill:var(--mr)}}.l-en{{fill:var(--en)}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:middle}}
ul.obs li{{margin:4px 0}}.state{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:14px;margin-bottom:14px}}
@media (max-width:800px){{.state{{grid-template-columns:1fr}}}}
.state img{{width:100%;border-radius:6px;border:1px solid var(--line)}}
.reads{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px}}
.read pre{{white-space:pre-wrap;margin:4px 0 0;font:13px/1.45 ui-monospace,Menlo,"Noto Sans Devanagari",monospace}}
.rn{{font-size:12px;color:var(--mute);font-weight:600}}.said{{margin-top:10px;font-size:14px}}
.said div{{padding:3px 0;border-top:1px dashed var(--line)}}.lowc{{color:var(--warn)}}
.tag{{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 4px;margin-right:4px;color:var(--mute)}}
button.play{{border:1px solid var(--line);background:var(--card);color:var(--acc);border-radius:50%;width:24px;height:24px;
cursor:pointer;padding:0;vertical-align:middle;margin-right:6px}}button.play svg{{width:10px;height:10px;fill:currentColor}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:var(--card)}}th,td{{border:1px solid var(--line);padding:5px 7px;text-align:right}}
th:first-child,td:first-child{{text-align:left}}td.best{{font-weight:700;color:var(--acc)}}.tw{{overflow-x:auto}}
.note{{border-left:3px solid var(--acc2);padding:6px 12px;background:var(--card);margin:10px 0}}
.ev{{border-collapse:collapse;width:100%;font-size:13px}}.ev td,.ev th{{border-bottom:1px solid var(--line);padding:4px 6px;
text-align:left;vertical-align:middle}}.evwrap{{max-height:520px;overflow:auto}}.evimg{{max-height:46px;max-width:100%;background:#222}}
</style></head><body>
<header><h1>Teacher Lens: {esc(o.name)}</h1>
<div class="sub">Lesson {mmss(dur)} long. Machine output: not checked by a person yet. Kept on our server only (the video shows students).</div></header>
<nav><div><a href="#overview">Overview</a><a href="#speech">Speech</a><a href="#board">Board</a><a href="#timeline">Timeline</a>
<a href="#tests">Test scores</a><a href="#missing">Not measured yet</a></div></nav><main>""")

    # overview
    P.append('<h2 id="overview">Overview</h2><div class="grid">')
    for k, v in [(mmss(dur), "lesson length"), (f"{100 * speech / dur:.0f}%", "of the time someone is speaking"),
                 (f"{len(asr)}", "spoken sentences"), (f"{sum(words) / (speech / 60):.0f}", "words per minute while speaking"),
                 (f"{len(stable)}", "stable board views (10 s or more)"), (f"{len(erases)}", "times the board was erased"),
                 (f"{math_lines}/{all_lines}", "board lines that are maths")]:
        P.append(f'<div class="card"><div class="k">{esc(k)}</div><div class="kl">{esc(v)}</div></div>')
    P.append("</div>")
    obs = [f"Language by time: " + ", ".join(f"{k} {v / 60:.1f} min ({100 * v / speech:.0f}%)" for k, v in
                                               sorted(langs.items(), key=lambda x: -x[1]))]
    full = [i for i in range(len(wpm)) if dur - i * win >= win / 2]  # a last stub of a few seconds is not a window
    if full:
        i_max, i_min = max(full, key=wpm.__getitem__), min(full, key=wpm.__getitem__)
        obs.append(f"Most talking at {mmss(i_max * win)}-{mmss(min(dur, (i_max + 1) * win))} ({wpm[i_max]:.0f} words/min), "
                   f"least at {mmss(i_min * win)}-{mmss(min(dur, (i_min + 1) * win))} ({wpm[i_min]:.0f} words/min).")
    for t0, t1, g, d in quiet:
        what = "board writing increased meanwhile (probably writing)" if d > 0 else (
            "board ink went down (erasing)" if d < 0 else "no board change")
        obs.append(f"Quiet for {g:.0f} s at {mmss(t0)}-{mmss(t1)}: {what}.")
    if erases:
        obs.append("Board erased at " + ", ".join(mmss(t) for t in erases) + ".")
    if agree:
        lo = sorted(agree.items(), key=lambda x: x[1])[:3]
        obs.append(f"Our OCR and {esc(names[main_tag])} agree {100 * statistics.mean(agree.values()):.0f}% on average; "
                   "least on " + ", ".join(f"{f} ({100 * v:.0f}%)" for f, v in lo) +
                   ". Where two different readers disagree, the reading needs a person to check it.")
    P.append('<div class="card"><b>Observations</b><ul class="obs">' + "".join(f"<li>{o_}</li>" for o_ in obs) + "</ul></div>")

    # speech
    P.append('<h2 id="speech">Speech</h2><div class="card"><b>Who is speaking which language, over the lesson</b>'
             '<div class="sub"><span class="dot l-hi" style="background:var(--hi)"></span>Hindi'
             '<span class="dot" style="background:var(--mr)"></span>Marathi<span class="dot" style="background:var(--en)"></span>'
             'English<span class="dot" style="background:var(--quiet)"></span>no speech</div>' + lang_strip(asr, dur) + "</div>")
    P.append('<div class="card" style="margin-top:10px"><b>Words per minute, every 5 minutes</b>' +
             bars(wpm, [mmss(k) for k in range(0, int(dur), win)], "words/min") + "</div>")
    P.append(f'<div class="note">{sum(c < low_c for c in conf)} sentences are in the weakest 10% of speech-model confidence; '
             'they are marked <span class="lowc">red</span> in the timeline. Typical cause here: English maths words spoken '
             'inside a Hindi sentence are written phonetically in Devanagari.</div>')

    # board
    P.append('<h2 id="board">Board</h2><div class="card"><b>Amount of writing on the board over time</b>'
             '<div class="sub">Ink after the teacher is removed (per-pixel median over 24 s). Red dashed lines: erasing.</div>' +
             line(ink, dur, marks=[(t, "erased") for t in erases]) + "</div>")
    if events:
        import cv2  # only for the v2 event pictures (run with the OCR venv)
        P[-1] = P[-1].replace("Ink after the teacher is removed (per-pixel median over 24 s).",
                              "Chalk on the board, the teacher masked out in every frame (board tracker v2).")
        rows_ev = []
        for e in events:
            st = next((x for x in allstates if x["t_to"] >= e["t_end"]), allstates[-1] if allstates else None)
            img = ""
            if st is not None and e["type"] == "write":
                im = cv2.imread(str(o / "board" / st["file"]))
                if im is not None:
                    x, y, w, h = e["box"]
                    c = im[max(0, y - 6):y + h + 6, max(0, x - 6):x + w + 6]
                    if c.size:
                        name = f"ev_{e['order']:03d}.jpg"
                        cv2.imwrite(str(D / "img" / name), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        img = f'<img class="evimg" loading="lazy" src="img/{name}" alt="writing {e["order"]}">'
            rows_ev.append(f'<tr><td>{e["order"]}</td><td>{mmss(e["t_start"])}-{mmss(e["t_end"])}</td>'
                           f'<td>{"wrote" if e["type"] == "write" else "erased"}</td><td>{esc(e["where"])}</td><td>{img}</td></tr>')
        P.append('<div class="card"><b>Board writing in order</b><div class="sub">Every piece of writing and every erase, '
                 'with its time and place on the board (found frame by frame, 2 per second).</div>'
                 '<div class="evwrap"><table class="ev"><tr><th>#</th><th>time</th><th></th><th>where</th><th>what</th></tr>' +
                 "".join(rows_ev) + "</table></div></div>")
    P.append('<div class="note">Readers shown: ' + ", ".join(esc(n) for n in names.values()) +
             ". New model versions are added as extra columns when their results are ready.</div>")

    # timeline
    P.append('<h2 id="timeline">Timeline</h2><div class="sub">Each stable board view, what every reader read, '
             'and what was said up to the end of that view. Press play to hear a sentence.</div><br>')
    used = set()
    prev = 0
    for b in stable:
        shutil.copy(o / "board" / b["file"], D / "img" / b["file"])
        P.append(f'<div class="card state"><div><a href="img/{b["file"]}" target="_blank"><img loading="lazy" '
                 f'src="img/{b["file"]}" alt="board {mmss(b["t_from"])}"></a><div class="sub">{mmss(b["t_from"])}-'
                 f'{mmss(b["t_to"])} &middot; {b["file"]}' +
                 (f' &middot; OCR/VLM agreement {100 * agree[b["file"]]:.0f}%' if b["file"] in agree else "") +
                 '</div></div><div><div class="reads">')
        for t, rows in R.items():
            r = next((x for x in rows if x["file"] == b["file"]), None)
            txt = "\n".join(tidy(r["text"])) if r else "(not read)"
            P.append(f'<div class="read"><div class="rn">{esc(names[t])}</div><pre>{esc(txt) or "(nothing read)"}</pre></div>')
        P.append('</div><div class="said">')
        for i, u in enumerate(asr):
            if prev <= u["start"] < b["t_to"] and u["text"]:
                used.add(i)
                c = u["conf"][u["lang"]]
                P.append(f'<div class="{"lowc" if c < low_c else ""}"><button class="play" data-a="audio/u{i:03d}.mp3" '
                         f'aria-label="play"><svg viewBox="0 0 10 10"><path d="M2 1l7 4-7 4z"/></svg></button>'
                         f'<span class="tag">{mmss(u["start"])}</span><span class="tag">{u["lang"]}</span>{esc(u["text"])}</div>')
        P.append("</div></div></div>")
        prev = b["t_to"]
    rest = [(i, u) for i, u in enumerate(asr) if i not in used and u["start"] >= prev and u["text"]]
    if rest:
        P.append(f'<div class="card"><b>{mmss(prev)} - end (no new stable board view)</b><div class="said">')
        for i, u in rest:
            P.append(f'<div><button class="play" data-a="audio/u{i:03d}.mp3" aria-label="play"><svg viewBox="0 0 10 10">'
                     f'<path d="M2 1l7 4-7 4z"/></svg></button><span class="tag">{mmss(u["start"])}</span>'
                     f'<span class="tag">{u["lang"]}</span>{esc(u["text"])}</div>')
        P.append("</div></div>")

    # tests
    P.append('<h2 id="tests">Test scores</h2><div class="sub">Measured on test images and audio with known correct '
             'text, not on this lesson.</div>')
    bench = json.loads(Path(a.bench).read_text()) if Path(a.bench).exists() else {}
    cols = []
    for s in bench.values():
        for t in s:
            if t not in cols:
                cols.append(t)
    if bench:
        P.append('<div class="card"><b>Reading text from images</b> <span class="sub">chrF++, 0-100, higher is better '
                 '(how much of the true text was read correctly)</span><div class="tw"><table><tr><th>Test set</th>' +
                 "".join(f"<th>{esc('Our OCR' if c == 'ours' else c)}</th>" for c in cols) + "</tr>")
        for sname, s in bench.items():
            vals = {c: s[c]["chrf++"] for c in cols if c in s}
            best = max(vals.values()) if vals else None
            P.append(f"<tr><td>{esc(sname)} <span class='sub'>({next(iter(s.values()))['n']})</span></td>" + "".join(
                f'<td class="{"best" if c in vals and vals[c] == best else ""}">{vals[c]:.1f}</td>' if c in vals else "<td></td>"
                for c in cols) + "</tr>")
        P.append("</table></div></div>")
    if Path(a.asr_scores).exists():
        rows = asr_scores(a.asr_scores)
        P.append('<div class="card" style="margin-top:10px"><b>Speech to text</b> <span class="sub">word error rate %, '
                 'lower is better</span><div class="tw"><table><tr><th>Model</th><th>Test set</th><th>clips</th><th>WER %</th>'
                 '<th>CER %</th></tr>' + "".join(
                     f"<tr><td>{esc(r['model'])}</td><td>{esc(r['set'].lstrip('_'))}</td><td>{r['n']}</td><td>{r['wer']:.1f}</td>"
                     f"<td>{r['cer']:.1f}</td></tr>" for r in rows) + "</table></div></div>")

    # missing
    P.append('<h2 id="missing">Not measured yet</h2><div class="card"><ul class="obs">'
             "<li><b>Student engagement</b>: needs student voices told apart from the teacher, and questions and "
             "answers detected. Not built yet.</li>"
             "<li><b>Correctness of the explanation</b>: needs the chapter syllabus to compare against.</li>"
             "<li><b>Accuracy on this lesson</b>: needs a person to write the correct board text and speech for "
             "part of it. The scores above are from test sets.</li></ul></div>")
    P.append("""</main><script>
let cur=null;document.querySelectorAll('button.play').forEach(b=>b.onclick=()=>{if(cur){cur.pause();}
cur=new Audio(b.dataset.a);cur.play();});
</script></body></html>""")
    (D / "index.html").write_text("\n".join(P), encoding="utf-8")
    print("wrote", D / "index.html", "readers:", ", ".join(names.values()))


if __name__ == "__main__":
    main()
