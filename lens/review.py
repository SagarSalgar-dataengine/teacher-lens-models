"""Correction page for the pilot: a reviewer fixes board readings and speech sentences; every fix is saved as
labelled real-classroom data (the data we need to measure real accuracy and train on real lessons).

Runs only on our server, bound to 127.0.0.1 (the recording shows students); open it through the ssh tunnel.
Python standard library only.

  ~/indic-doc-ocr/.venv/bin/python ~/teacher-lens/lens/review.py LESSON_DIR [--port 7864] [--vlm ft_v3h]
  ... review.py LESSON_DIR --export      -> LESSON_DIR/review/board_gt.json + speech_gt.jsonl (+ clips)

Saved: LESSON_DIR/review/corrections.jsonl (every save, never overwritten; the newest save of an item wins).
Boards where our OCR and the VLM disagree come first: those are the ones most likely to be wrong.
"""
import argparse
import datetime
import difflib
import html
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOCK = threading.Lock()


def norm(t):
    return " ".join(str(t).replace("$", "").split())


class Lesson:
    def __init__(self, d, vlm=None):
        self.d = Path(d).resolve()
        self.bd = self.d / "board"
        self.rv = self.d / "review"
        (self.rv / "clips").mkdir(parents=True, exist_ok=True)
        self.log = self.rv / "corrections.jsonl"
        vf = self.bd / f"vlm_{vlm}.json" if vlm else max(self.bd.glob("vlm_*.json"), key=lambda p: p.stat().st_mtime)
        self.vlm_name = vf.stem[4:]
        V = {r["file"]: r["text"] for r in json.loads(vf.read_text(encoding="utf-8"))}
        of = next((self.bd / f for f in ("ocr_ours_rec_v37o.json", "ocr_ours.json") if (self.bd / f).exists()), None)
        O = {r["file"]: r["text"] for r in json.loads(of.read_text(encoding="utf-8"))} if of else {}
        states = json.loads((self.bd / "states.json").read_text())["states"]
        self.boards = []
        for s in states:
            f = s["file"]
            if f not in V:
                continue
            ag = difflib.SequenceMatcher(None, norm(V[f]), norm(O.get(f, "")), autojunk=False).ratio() if O else None
            self.boards.append({"id": f, "t_from": s["t_from"], "t_to": s["t_to"], "vlm": V[f], "ocr": O.get(f, ""),
                                "agree": None if ag is None else round(100 * ag, 1)})
        self.speech = [{"id": f"u{i:04d}", "i": i, "start": u["start"], "end": u["end"], "text": u["text"],
                        "lang": u["lang"]} for i, u in enumerate(json.loads((self.d / "transcript.json").read_text(encoding="utf-8")))]

    def latest(self):
        out = {}
        if self.log.exists():
            for l in open(self.log, encoding="utf-8"):
                r = json.loads(l)
                out[(r["kind"], r["id"])] = r
        return out

    def save(self, r):
        ok_ids = {"board": {b["id"] for b in self.boards}, "speech": {u["id"] for u in self.speech}}
        if r.get("kind") not in ok_ids or r.get("id") not in ok_ids[r["kind"]]:
            raise ValueError("unknown item")
        if r.get("verdict") not in ("correct", "fixed", "unreadable"):
            raise ValueError("bad verdict")
        if r["kind"] == "speech" and r.get("lang") not in ("hi", "mr", "en", "mixed"):
            raise ValueError("bad language")
        rec = {"kind": r["kind"], "id": r["id"], "verdict": r["verdict"], "text": str(r.get("text", "")),
               "lang": r.get("lang"), "reviewer": str(r.get("reviewer", ""))[:40],
               "machine": self.machine(r["kind"], r["id"]),
               "time": datetime.datetime.now().isoformat(timespec="seconds")}
        with LOCK, open(self.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def machine(self, kind, i):
        if kind == "board":
            b = next(b for b in self.boards if b["id"] == i)
            return {"reader": self.vlm_name, "text": b["vlm"]}
        u = next(u for u in self.speech if u["id"] == i)
        return {"text": u["text"], "lang": u["lang"]}

    def clip(self, i):
        f = self.rv / "clips" / f"{i}.mp3"
        u = next(u for u in self.speech if u["id"] == i)
        if not f.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-ss", f"{u['start']:.2f}", "-to",
                            f"{u['end']:.2f}", "-i", str(self.d / "audio.wav"), "-ac", "1", "-b:a", "48k", str(f)], check=True)
        return f

    def export(self):
        """labelled data from the newest save of each item ('unreadable' items are left out)"""
        L = self.latest()
        board = {i: r["text"] for (k, i), r in L.items() if k == "board" and r["verdict"] != "unreadable"}
        (self.rv / "board_gt.json").write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
        n = 0
        with open(self.rv / "speech_gt.jsonl", "w", encoding="utf-8") as f:
            for (k, i), r in sorted(L.items()):
                if k != "speech" or r["verdict"] == "unreadable":
                    continue
                u = next(u for u in self.speech if u["id"] == i)
                wav = self.rv / "clips" / f"{i}.wav"
                if not wav.exists():
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-ss", f"{u['start']:.2f}", "-to",
                                    f"{u['end']:.2f}", "-i", str(self.d / "audio.wav"), "-ac", "1", "-ar", "16000",
                                    str(wav)], check=True)
                f.write(json.dumps({"id": i, "audio_filepath": str(wav), "duration": round(u["end"] - u["start"], 2),
                                    "text": r["text"], "lang": r["lang"], "machine_text": u["text"],
                                    "machine_lang": u["lang"]}, ensure_ascii=False) + "\n")
                n += 1
        fixed = sum(r["verdict"] == "fixed" for r in L.values())
        print(json.dumps({"boards": len(board), "speech": n, "of which fixed": fixed, "dir": str(self.rv)}))


def mmss(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


PLAY = '<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M2 1l7 4-7 4z"/></svg>'


def page(L):
    e = html.escape
    done = L.latest()
    order = sorted(L.boards, key=lambda b: (b["agree"] if b["agree"] is not None else 0, b["t_from"]))
    B = []
    for b in order:
        s = done.get(("board", b["id"]))
        txt = s["text"] if s else b["vlm"]
        flag = "" if b["agree"] is None else (f'<span class="pill ok">readers agree {b["agree"]}%</span>' if b["agree"] >= 98
                                              else f'<span class="pill chk">please check: readers agree {b["agree"]}%</span>')
        B.append(f"""<section class="item{' done' if s else ''}" data-kind="board" data-id="{e(b['id'])}">
<div class="meta">{mmss(b['t_from'])}–{mmss(b['t_to'])} {flag}<span class="st">{'saved: ' + e(s['verdict']) if s else ''}</span></div>
<div class="bgrid"><img loading="lazy" src="/f/board/{e(b['id'])}" alt="board at {mmss(b['t_from'])}">
<div><label>Board text (one line per board line; maths as you would type it, e.g. x^2, 3/4)</label>
<textarea rows="{max(4, txt.count(chr(10)) + 2)}">{e(txt)}</textarea>
<details><summary>Our OCR read</summary><pre>{e(b['ocr'])}</pre></details>
<div class="btns"><button data-v="correct">Correct as shown</button><button data-v="fixed" class="pri">Save my fix</button>
<button data-v="unreadable">Can't read</button></div></div></div></section>""")
    S = []
    for u in L.speech:
        s = done.get(("speech", u["id"]))
        txt, lang = (s["text"], s["lang"]) if s else (u["text"], u["lang"])
        opts = "".join(f'<option value="{k}"{" selected" if k == lang else ""}>{n}</option>'
                       for k, n in (("hi", "Hindi"), ("mr", "Marathi"), ("en", "English"), ("mixed", "Mixed")))
        S.append(f"""<section class="item{' done' if s else ''}" data-kind="speech" data-id="{u['id']}">
<div class="meta"><button class="play" data-clip="/clip/{u['id']}.mp3" aria-label="play">{PLAY}</button>{mmss(u['start'])}–{mmss(u['end'])}
<select>{opts}</select><span class="st">{'saved: ' + e(s['verdict']) if s else ''}</span></div>
<textarea rows="2">{e(txt)}</textarea>
<div class="btns"><button data-v="correct">Correct as shown</button><button data-v="fixed" class="pri">Save my fix</button>
<button data-v="unreadable">Can't hear</button></div></section>""")
    nb = sum(1 for k in done if k[0] == "board")
    ns = sum(1 for k in done if k[0] == "speech")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lesson Review</title><style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e3e2dd;--acc:#2f6f5e;--warn:#a33b2b;--ok:#2f6f5e}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151614;--card:#1f201e;--ink:#ecebe6;--mute:#a09f98;--line:#33342f;--acc:#6cbfa6;--warn:#e07b69;--ok:#6cbfa6}}}}
:root[data-theme="dark"]{{--bg:#151614;--card:#1f201e;--ink:#ecebe6;--mute:#a09f98;--line:#33342f;--acc:#6cbfa6;--warn:#e07b69;--ok:#6cbfa6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Noto Sans Devanagari",sans-serif}}
header,main{{max-width:1200px;margin:auto;padding:12px 16px}}h1{{font-size:21px;margin:0}}.sub{{color:var(--mute);font-size:13px}}
nav{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:2}}
nav div{{max-width:1200px;margin:auto;padding:8px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}}
nav button.tab{{border:0;background:none;color:var(--mute);font:inherit;cursor:pointer;padding:4px 2px;border-bottom:2px solid transparent}}
nav button.tab.on{{color:var(--ink);border-color:var(--acc)}}input,select,textarea{{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 6px}}
textarea{{width:100%;font:14px/1.5 ui-monospace,Menlo,"Noto Sans Devanagari",monospace}}
.item{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:10px 0}}.item.done{{opacity:.72}}
.meta{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:13px;color:var(--mute);margin-bottom:6px}}
.bgrid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px}}@media (max-width:800px){{.bgrid{{grid-template-columns:1fr}}}}
.bgrid img{{width:100%;border-radius:6px;border:1px solid var(--line)}}label{{font-size:12px;color:var(--mute)}}
pre{{white-space:pre-wrap;font:13px/1.45 ui-monospace,Menlo,"Noto Sans Devanagari",monospace;margin:4px 0}}
.btns{{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}}.btns button{{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:6px;padding:5px 10px;cursor:pointer}}
.btns button.pri{{background:var(--acc);border-color:var(--acc);color:var(--bg)}}.pill{{font-size:12px;border-radius:10px;padding:0 8px;border:1px solid}}
.pill.ok{{color:var(--ok)}}.pill.chk{{color:var(--warn)}}.st{{margin-left:auto;color:var(--ok)}}.st.err{{color:var(--warn)}}
button.play{{border:1px solid var(--line);background:var(--card);color:var(--acc);border-radius:50%;width:26px;height:26px;cursor:pointer;padding:0}}
button.play svg{{width:10px;height:10px;fill:currentColor}}.hide{{display:none}}
</style></head><body>
<header><h1>Lesson review</h1><div class="sub">{e(L.d.name)} · board reader {e(L.vlm_name)} · Kept on our server only (the video shows students).
Every save is kept as a checked example. Boards where our two readers disagree are listed first.</div></header>
<nav><div><button class="tab on" data-t="boards">Board ({nb}/{len(L.boards)} checked)</button>
<button class="tab" data-t="speech">Speech ({ns}/{len(L.speech)} checked)</button>
<label>Reviewer <input id="who" size="12"></label><label><input type="checkbox" id="todo"> only not yet checked</label></div></nav>
<main><div id="boards">{''.join(B)}</div><div id="speech" class="hide">{''.join(S)}</div></main>
<audio id="au"></audio><script>
const who=document.getElementById('who');try{{who.value=localStorage.getItem('rv_who')||''}}catch(e){{}}
who.onchange=()=>{{try{{localStorage.setItem('rv_who',who.value)}}catch(e){{}}}};
document.querySelectorAll('nav .tab').forEach(b=>b.onclick=()=>{{document.querySelectorAll('nav .tab').forEach(x=>x.classList.toggle('on',x===b));
['boards','speech'].forEach(t=>document.getElementById(t).classList.toggle('hide',t!==b.dataset.t))}});
const todo=document.getElementById('todo');todo.onchange=()=>document.querySelectorAll('.item.done').forEach(s=>s.classList.toggle('hide',todo.checked));
const au=document.getElementById('au');
document.addEventListener('click',async ev=>{{
 const p=ev.target.closest('button.play');if(p){{au.src=p.dataset.clip;au.play();return}}
 const b=ev.target.closest('.btns button');if(!b)return;
 const s=b.closest('.item'),st=s.querySelector('.st');
 if(!who.value.trim()){{st.textContent='enter reviewer name first';st.classList.add('err');who.focus();return}}
 const body={{kind:s.dataset.kind,id:s.dataset.id,verdict:b.dataset.v,text:s.querySelector('textarea').value,
   lang:s.querySelector('select')?s.querySelector('select').value:null,reviewer:who.value.trim()}};
 st.textContent='saving…';st.classList.remove('err');
 try{{const r=await fetch('/save',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(body)}});
  if(!r.ok)throw new Error(await r.text());st.textContent='saved: '+body.verdict;s.classList.add('done');
  if(todo.checked)s.classList.add('hide')}}catch(e){{st.textContent='not saved: '+e.message;st.classList.add('err')}}
}});
</script></body></html>"""


def handler(L):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="text/html; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            try:
                if p == "/":
                    return self.send(200, page(L).encode())
                if p.startswith("/clip/") and p.endswith(".mp3"):
                    return self.send(200, L.clip(p[6:-4]).read_bytes(), "audio/mpeg")
                if p.startswith("/f/board/"):
                    f = (L.bd / p[9:]).resolve()
                    if f.parent == L.bd and f.suffix in (".jpg", ".png") and f.exists():
                        return self.send(200, f.read_bytes(), "image/jpeg" if f.suffix == ".jpg" else "image/png")
                self.send(404, b"not found", "text/plain")
            except StopIteration:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/save":
                return self.send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 200000:
                    raise ValueError("too long")
                rec = L.save(json.loads(self.rfile.read(n)))
                self.send(200, json.dumps(rec, ensure_ascii=False).encode(), "application/json")
            except (ValueError, KeyError, json.JSONDecodeError) as ex:
                self.send(400, str(ex).encode(), "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lesson")
    ap.add_argument("--port", type=int, default=7864)
    ap.add_argument("--vlm", default=None, help="board reader tag (vlm_<tag>.json); default the newest")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    L = Lesson(a.lesson, a.vlm)
    if a.export:
        return L.export()
    print(f"review page on 127.0.0.1:{a.port}: {len(L.boards)} boards, {len(L.speech)} sentences", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), handler(L)).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
