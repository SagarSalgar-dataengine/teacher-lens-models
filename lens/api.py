"""Private Teacher Lens API: a classroom lesson video -> what was said (timed, per sentence, Hindi / Marathi / English)
and what was written on the board (each board state read by our fine-tuned VLM), on one timeline. Also the board
reader alone. Every call needs an API key (lens/keys.py). Same design as the OCR and speech APIs.

  GET  /v1/health             no key; is the service up, is the VLM loaded
  POST /v1/board/read         a board image (form field "file") -> its text, read by the VLM.
                              session=<any id>: the board is compared with the last one read in that session first;
                              if nothing changed the VLM is NOT run and the earlier text is returned (status "unchanged")
  POST /v1/lesson             a lesson video (form field "file") -> job id (202); poll GET /v1/jobs/{id}
  GET  /v1/jobs/{id}          status, current step, and the result of a lesson job made with this key
  GET  /v1/services           the ASR / OCR services this server uses, and whether they answer now

How a lesson is processed (the measured pipeline, scripts/lesson_timed.sh, run as one job):
  1. audio out of the video (ffmpeg, FLAC)
  2. speech -> text by OUR ASR API (ASR_URL, POST /v1/auto/transcribe: voice activity, language   } at the same
     per sentence, our models; the same code as lens/transcribe.py --lid)                           } time
  3. board tracker here (lens/board2.py: teacher masked out, every write / erase, a board state at each erase)
  4. each board state that lasted >= 10 s: if the chalk shows it is the same as the last state read
     (lens/board_same.py), the earlier reading is reused and NOTHING is run; else OUR OCR API (OCR_URL,
     POST /v1/read?mode=board, the v3.7 board reader) reads it and the VLM (Qwen3.5-2B + our LoRA ft_v3, the same
     function as /v1/board/read) reads it with that OCR text as a hint
  5. one timeline: every sentence with the board state on screen and whether the board changed since the sentence
     before ("same as before" means nothing new to read: no OCR or VLM work was spent there)

Privacy: lesson videos show minors. The upload is written to a private work folder only for the job, and that folder
(video, audio, frames, board images) is deleted when the job ends; results are kept in memory for 1 hour; the usage
log has key, endpoint, minutes and compute time, never video, audio, images or text.

  ~/uns/bin/python -m lens.api --port 7868 --host 127.0.0.1 [--allow PROXY_IP_OR_RANGE]
"""
import argparse
import asyncio
import contextlib
import io
import ipaddress
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lens.keys import check  # noqa: E402

# speech and board OCR come from OUR hosted services (the same APIs everyone else uses), not from local copies:
#   ASR_URL  the speech API (indic-asr), lang "auto" = Hindi / Marathi / English chosen per sentence
#   OCR_URL  the OCR API (indic-doc-ocr), mode "board" = the board line reader
# keys: ASR_KEY / OCR_KEY in the environment, or the files api/asr_key, api/ocr_key (never logged)
ASR_URL = os.environ.get("ASR_URL", "http://127.0.0.1:7865").rstrip("/")
OCR_URL = os.environ.get("OCR_URL", "http://127.0.0.1:7866").rstrip("/")
PY = os.environ.get("LENS_PY", sys.executable)   # the board tracker (lens/board2.py) runs in this same environment
VLM_BASE = os.environ.get("VLM_BASE", "Qwen/Qwen3.5-2B")
VLM_ADAPTER = os.environ.get("VLM_ADAPTER", str(ROOT / "runs/ft_v3/final"))
WORK = Path(os.environ.get("LENS_WORK", tempfile.gettempdir())) / "lens_jobs"
THREADS = int(os.environ.get("LENS_THREADS", "8"))
# GPU memory the board tracker needs (measured peak of lens/board2.py on a 26-min lesson: 2666 MB, CUDA context included). When
# less is free (a small GPU shared with other models), the VLM waits in CPU memory while the tracker runs.
TRACKER_GPU_MB = int(os.environ.get("TRACKER_GPU_MB", "2800"))

MAX_VIDEO_MB = 4096
MAX_IMAGE_MB = 20
MIN_STATE_S = 10           # board states shorter than this are not read (the measured setting)
JOB_TTL_S = 3600
JOBS_PER_KEY, JOBS_TOTAL = 2, 4
SESSION_TTL_S = 3600
PUBLIC = {"/v1/health", "/docs", "/openapi.json", "/docs/oauth2-redirect"}
INFO = {"board_reader": "Qwen3.5-2B (Alibaba, Apache-2.0) + our LoRA ft_v3, given our OCR's reading as a hint",
        "speech": "our ASR: IndicConformer hi/mr (AI4Bharat, MIT), Parakeet en (NVIDIA, CC-BY-4.0), language per sentence",
        "tested_board_chrf": {"board_test": 88.5, "board_math": 92.2, "board_content": 83.3},
        "note": "chrF++ 0-100 on our synthetic board test sets (no labelled real classroom boards exist yet)"}
STEPS = ["audio", "speech (ASR API) + board tracking", "board reading (OCR API hint + VLM)", "timeline"]

app = FastAPI(title="Teacher Lens API", version="1.0",
              description="Classroom lesson video -> speech + board timeline; board reader. Authorization: Bearer <key>.")
DOCS_KEY = [Depends(HTTPBearer(auto_error=False, description="Paste your key (sk_lens_...)"))]
_jobs, _sessions = {}, {}
_calls, _minutes = {}, {}
_lim_lock = threading.Lock()
_vlm = {"model": None, "proc": None, "lock": None}
_lesson_sem = None
USAGE = ROOT / "api" / "usage.jsonl"


@app.middleware("http")
async def _gate(request: Request, call_next):
    """refuse a missing / bad key, or an oversized or unsized upload, BEFORE the body is read"""
    if request.url.path not in PUBLIC:
        if check(key_of(request.headers, request.query_params)) is None:
            return JSONResponse({"detail": "missing or invalid API key"}, 401, headers={"WWW-Authenticate": "Bearer"})
        if request.method == "POST":
            n = request.headers.get("content-length")
            if n is None:
                return JSONResponse({"detail": "Content-Length required"}, 411)
            cap = MAX_VIDEO_MB if request.url.path.endswith("/lesson") else MAX_IMAGE_MB
            if int(n) > (cap << 20) + (1 << 16):
                return JSONResponse({"detail": f"file larger than {cap} MB"}, 413)
    return await call_next(request)


ALLOW = {"127.0.0.1"}
NETS = []
PROXY_PREFIX = os.environ.get("PROXY_PREFIX", "/lens")


def ip_allowed(ip):
    if ip in ALLOW:
        return True
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(a in n for n in NETS)


class Gatekeeper:
    """raw ASGI wrapper: refuse any connection that is not from this server or the proxy, before anything is read"""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            ip = (scope.get("client") or ("", 0))[0]
            if not ip_allowed(ip):
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} refused connection from {ip}", flush=True)
                if scope["type"] == "http":
                    await send({"type": "http.response.start", "status": 403,
                                "headers": [(b"content-type", b"application/json")]})
                    return await send({"type": "http.response.body", "body": b'{"detail": "forbidden"}'})
                return await send({"type": "websocket.close", "code": 4403})
            if ip != "127.0.0.1" or dict(scope.get("headers") or []).get(b"x-forwarded-prefix") == PROXY_PREFIX.encode():
                scope = {**scope, "root_path": PROXY_PREFIX}
        return await self.inner(scope, receive, send)


def key_of(headers, query):
    a = headers.get("authorization", "")
    if a.lower().startswith("bearer "):
        return a[7:].strip()
    return headers.get("x-api-key") or query.get("api_key")


def client_ip(headers, scope_client):
    if headers.get("x-forwarded-for"):
        return headers["x-forwarded-for"].split(",")[0].strip()
    return (scope_client or ("", 0))[0]


def usage(rec, **kw):
    row = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "key": rec["id"], "name": rec["name"], **kw}
    USAGE.parent.mkdir(parents=True, exist_ok=True)
    with _lim_lock, open(USAGE, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def auth(request: Request):
    rec = check(key_of(request.headers, request.query_params))
    if rec is None:
        raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
    now = time.time()
    with _lim_lock:
        q = _calls.setdefault(rec["id"], deque())
        while q and q[0] < now - 60:
            q.popleft()
        if len(q) >= rec["rpm"]:
            raise HTTPException(429, f"limit of {rec['rpm']} requests per minute reached")
        day, n = _minutes.get(rec["id"], ("", 0.0))
        if day == time.strftime("%Y-%m-%d") and n >= rec["minutes_per_day"]:
            raise HTTPException(429, f"limit of {rec['minutes_per_day']} minutes of video per day reached")
        q.append(now)
    return rec


def count_minutes(rec, m):
    with _lim_lock:
        today = time.strftime("%Y-%m-%d")
        day, k = _minutes.get(rec["id"], ("", 0.0))
        _minutes[rec["id"]] = (today, (k if day == today else 0.0) + m)


# ---------------------------------------------------------------- the VLM (one model in GPU memory, one read at a time)
def _load_vlm():
    from vlm.bench import load
    _vlm["model"], _vlm["proc"] = load(VLM_BASE, "bf16", VLM_ADAPTER, "unsloth")


def vlm_read(img, hint=None):
    """PIL image -> (text, seconds, loop note). The measured settings of lens/vlm_read.py (block prompt, loop guard)."""
    import torch
    from vlm.bench import prep_img, user_text
    from lens.vlm_read import looping, unloop
    model, proc = _vlm["model"], _vlm["proc"]
    im = prep_img(img.convert("RGB"), "block")
    msgs = [{"role": "user", "content": [{"type": "image", "image": im},
                                         {"type": "text", "text": user_text("block", hint)}]}]
    x = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                 return_tensors="pt", enable_thinking=False).to(model.device)
    t0 = time.time()
    with torch.inference_mode():
        y = model.generate(**x, max_new_tokens=600, do_sample=False)
    text = proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    loop = looping(text)
    if loop:  # a repetition loop: read once more with a penalty; if it still loops, cut the repeats and say so
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=600, do_sample=False, repetition_penalty=1.15)
        text = proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        loop = "repeated lines cut" if looping(text) else "fixed by re-reading"
        if loop == "repeated lines cut":
            text = unloop(text)
    return text, round(time.time() - t0, 2), loop or None


def gpu_free_mb():
    import torch
    return torch.cuda.mem_get_info()[0] >> 20 if torch.cuda.is_available() else 0


def vlm_move(dev):
    import torch
    _vlm["model"].to(dev)
    torch.cuda.empty_cache()


async def read_board(img, hint=None):
    async with _vlm["lock"]:
        return await asyncio.to_thread(vlm_read, img, hint)


# ---------------------------------------------------------------- board reader endpoint
@app.post("/v1/board/read", dependencies=DOCS_KEY)
async def board_read(request: Request, file: UploadFile = File(...),
                     session: str = Form("", description="any id: compare with the last board read in this session "
                                                         "and skip the VLM when nothing changed"),
                     hint: str = Form("", description="optional: an OCR reading of the same board, given to the VLM"),
                     force: bool = Form(False, description="true: read even if the board is unchanged")):
    import cv2
    from PIL import Image
    from lens.board_same import change, ink
    rec = auth(request)
    data = await file.read(MAX_IMAGE_MB << 20 | 1)
    if len(data) > MAX_IMAGE_MB << 20:
        raise HTTPException(413, f"file larger than {MAX_IMAGE_MB} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(400, "not a readable image") from None
    t0 = time.perf_counter()
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    mask = ink(bgr)
    sk = (rec["id"], session) if session else None
    now = time.time()
    for k in [k for k, s in _sessions.items() if now - s["t"] > SESSION_TTL_S]:
        _sessions.pop(k, None)
    last = _sessions.get(sk) if sk else None
    if last is not None and not force and last["ink"].shape == mask.shape:
        c = change(mask, last["ink"])
        if same_board(c):
            last["t"] = now
            usage(rec, endpoint="board/read", ip=client_ip(request.headers, request.client), vlm=False)
            return {"status": "unchanged", "vlm_run": False, "text": last["text"], "change": c,
                    "note": "the board shows nothing new since the last reading in this session; that reading is returned",
                    "compute_s": round(time.perf_counter() - t0, 2)}
    text, s, loop = await read_board(img, hint or None)
    if sk:
        _sessions[sk] = {"ink": mask, "text": text, "t": now}
    usage(rec, endpoint="board/read", ip=client_ip(request.headers, request.client), vlm=True, compute_s=s)
    out = {"status": "read", "vlm_run": True, "text": text, "compute_s": round(time.perf_counter() - t0, 2)}
    if last is not None and last["ink"].shape == mask.shape:
        out["change"] = change(mask, last["ink"])
    if loop:
        out["loop"] = loop
    return out


def same_board(c):
    """unchanged = less new chalk and less removed chalk than one small written mark (lens/board_same.MIN_PX)"""
    from lens.board_same import MIN_PX
    return c["new"] < MIN_PX and c["gone"] < MIN_PX


# ---------------------------------------------------------------- our ASR / OCR services
def service_key(name):
    k = os.environ.get(f"{name.upper()}_KEY", "").strip()
    f = ROOT / "api" / f"{name}_key"
    if not k and f.exists():
        k = f.read_text().strip()
    if not k:
        raise RuntimeError(f"no {name.upper()} key: set {name.upper()}_KEY or put it in api/{name}_key")
    return k


async def service_job(base, name, path, file_path, mime, params, label, timeout_s=7200):
    """upload a file to one of our services as a background job, wait for it -> the result JSON"""
    import httpx
    h = {"Authorization": f"Bearer {service_key(name)}"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as c:
        with open(file_path, "rb") as f:
            r = await c.post(base + path, params={**params, "wait": "false"}, headers=h,
                             files={"file": (Path(file_path).name, f, mime)})
        if r.status_code not in (200, 202):
            raise RuntimeError(f"{label}: {r.status_code} {r.text[:200]}")
        v = r.json()
        t_end = time.time() + timeout_s
        while v.get("status") in ("queued", "running"):
            if time.time() > t_end:
                raise RuntimeError(f"{label}: no result after {timeout_s} s")
            await asyncio.sleep(2)
            r = await c.get(f"{base}/v1/jobs/{v['job_id']}", headers=h)
            if r.status_code not in (200, 500):
                raise RuntimeError(f"{label}: {r.status_code} {r.text[:200]}")
            v = r.json()
    if v.get("status") != "done":
        raise RuntimeError(f"{label} failed: {v.get('error', v)}")
    return v


async def board_hint(img_path):
    """our OCR API in board mode: its reading is given to the VLM as a hint (the measured set-up)"""
    v = await service_job(OCR_URL, "ocr", "/v1/read", img_path, "image/jpeg", {"mode": "board"}, "board OCR (OCR API)")
    return v["pages"][0]["text"] if v.get("pages") else ""


async def service_up(base):
    import httpx
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            return (await c.get(base + "/v1/health")).status_code == 200
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------- lesson endpoint
async def run(label, cmd, cwd, log, env=None):
    with open(log, "w") as f:
        p = await asyncio.create_subprocess_exec(*cmd, cwd=str(cwd), stdout=f, stderr=asyncio.subprocess.STDOUT,
                                                 env={**os.environ, "OMP_NUM_THREADS": str(THREADS), **(env or {})})
        rc = await p.wait()
    if rc != 0:  # the Python error line if there is one (helper programs such as ffmpeg print after it), else the end
        lines = Path(log).read_text(errors="replace").strip().splitlines()
        err = [l for l in lines if re.match(r"^[A-Za-z_][\w.]*(Error|Exception)\b", l)]
        tail = err[-1:] if err else lines[-3:]
        raise RuntimeError(f"{label} failed: {' | '.join(tail)[-300:]}")


async def _lesson_job(jid, video, rec):
    from PIL import Image
    import cv2
    from lens.board_same import change, ink
    j = _jobs[jid]
    L = video.parent
    lat = {}
    t_all = time.perf_counter()

    def step(i):
        j["status"], j["step"], j["progress"] = "running", STEPS[i], round(i / len(STEPS), 2)

    try:
        async with _lesson_sem:
            step(0)
            t0 = time.perf_counter()
            p = await asyncio.create_subprocess_exec(
                "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json",
                str(video), stdout=asyncio.subprocess.PIPE)
            probe = json.loads((await p.communicate())[0] or b"{}")
            dur = float(probe.get("format", {}).get("duration", 0) or 0)
            vs = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
            if not vs:
                raise ValueError("no video stream in the file")
            has_audio = any(s.get("codec_type") == "audio" for s in probe.get("streams", []))
            if has_audio:  # the audio as FLAC (lossless, about half the size of WAV) for the speech API
                await run("ffmpeg", ["ffmpeg", "-v", "error", "-threads", "4", "-i", str(video), "-vn", "-ac", "1",
                                     "-ar", "16000", "-sample_fmt", "s16", "-c:a", "flac", "-y", str(L / "audio.flac")],
                          L, L / "ffmpeg.log")
            lat["audio"] = round(time.perf_counter() - t0, 1)

            step(1)  # speech (on the ASR service) and board tracking (here: person model on the GPU) side by side
            t0 = time.perf_counter()
            lent = False
            async with contextlib.AsyncExitStack() as st:
                if await asyncio.to_thread(gpu_free_mb) < TRACKER_GPU_MB:  # lend the VLM's GPU memory to the tracker
                    await st.enter_async_context(_vlm["lock"])  # board reads wait meanwhile (the VLM is not on the GPU)
                    await asyncio.to_thread(vlm_move, "cpu")
                    st.push_async_callback(asyncio.to_thread, vlm_move, "cuda")  # back before the lock is released
                    lent = True
                async def no_speech():  # a video without a sound track: the board is still read
                    return {"sentences": [], "languages": {}}
                speech, _ = await asyncio.gather(
                    service_job(ASR_URL, "asr", "/v1/auto/transcribe", L / "audio.flac", "audio/flac", {},
                                "speech to text (ASR API)") if has_audio else no_speech(),
                    run("board tracker", [PY, "-m", "lens.board2", str(video), str(L), "--out", "board"], ROOT,
                        L / "board2.log"))
            sentences = speech["sentences"]
            lat["speech + board tracking"] = round(time.perf_counter() - t0, 1)

            step(2)  # each board state: unchanged -> nothing is run; else our OCR's reading, then the VLM with it
            bd = L / "board"
            meta = json.loads((bd / "states.json").read_text())
            states, last, runs, skipped = [], None, 0, 0
            lat["board OCR"] = lat["board reading (VLM)"] = 0.0
            for s in meta["states"]:
                if s["t_to"] - s["t_from"] < MIN_STATE_S:
                    continue
                img = cv2.imread(str(bd / s["file"]))
                m = ink(img)
                sid = Path(s["file"]).stem
                row = {"id": sid, "t_from": s["t_from"], "t_to": s["t_to"]}
                c = change(m, last["ink"]) if last is not None else None
                if c is not None and same_board(c):
                    row.update(text=last["text"], read="same as " + last["id"] + " (OCR and VLM not run)", change=c)
                    skipped += 1
                else:
                    t1 = time.perf_counter()
                    hint = await board_hint(bd / s["file"])
                    lat["board OCR"] += time.perf_counter() - t1
                    t1 = time.perf_counter()
                    # opened with PIL, as in /v1/board/read and the measured runs: OpenCV decodes JPEG slightly differently,
                    # and the VLM's greedy reading can change with those pixels (6 of 27 states differed)
                    with Image.open(bd / s["file"]) as im:
                        text, sec, loop = await read_board(im.convert("RGB"), hint or None)
                    lat["board reading (VLM)"] += time.perf_counter() - t1
                    row.update(text=text, read="vlm", ocr_hint=hint, vlm_s=sec, **({"loop": loop} if loop else {}))
                    if c is not None:
                        row["change"] = c
                    last = {"ink": m, "text": text, "id": sid}
                    runs += 1
                states.append(row)
                j["progress"] = round((2 + len(states) / max(1, len(meta["states"]))) / len(STEPS), 2)
            lat["board OCR"] = round(lat["board OCR"], 1)
            lat["board reading (VLM)"] = round(lat["board reading (VLM)"], 1)

            step(3)
            events = json.loads((bd / "events.json").read_text())
            timeline, prev = [], None
            for x in sentences:
                mid = (x["start"] + x["end"]) / 2
                st = next((s for s in states if s["t_to"] >= mid), states[-1] if states else None)
                cur = st["id"] if st else None
                seg = {"start": x["start"], "end": x["end"], "lang": x["lang"], "speech": x["text"], "board_state": cur}
                if cur is None:
                    seg["board"] = "no writing yet"
                elif cur == prev:
                    seg["board"] = "same as before"
                else:
                    seg["board"] = "changed"
                    seg["board_text"] = st["text"]
                timeline.append(seg)
                prev = cur
            ev = [{k: e[k] for k in ("type", "t_start", "t_end", "where", "order") if k in e} for e in events["events"]]
            lat["timeline"] = 0.0
            total = round(time.perf_counter() - t_all, 1)
            j["result"] = {
                "video": {"duration_s": round(dur, 1), "width": vs.get("width"), "height": vs.get("height")},
                "summary": {"sentences": len(sentences), "board_states": len(meta["states"]),
                            "board_states_used": len(states), "vlm_runs": runs, "vlm_skipped_board_unchanged": skipped,
                            "board_writes": sum(e["type"] == "write" for e in ev),
                            "board_erases": sum(e["type"] == "erase" for e in ev),
                            "has_audio": has_audio, "asr_languages": speech.get("languages"), "vlm_moved_off_gpu_during_tracking": lent},
                "timeline": timeline,
                "board_states": states,
                "board_events": ev,
                "latency_s": {**lat, "total": total},
                "real_time_factor": round(total / dur, 3) if dur else None}
            j["status"], j["progress"], j["step"] = "done", 1.0, "done"
            count_minutes(rec, dur / 60)
            usage(rec, endpoint="lesson", ip=j.get("ip"), minutes=round(dur / 60, 2), compute_s=total,
                  vlm_runs=runs, vlm_skipped=skipped)
    except Exception as x:  # noqa: BLE001
        j["status"], j["error"] = "failed", f"{type(x).__name__}: {x}"
    finally:
        shutil.rmtree(L, ignore_errors=True)  # video, audio, frames, board images: never kept
    j["done_t"] = time.time()


@app.post("/v1/lesson", dependencies=DOCS_KEY)
async def lesson(request: Request, file: UploadFile = File(...)):
    rec = auth(request)
    _reap()
    active = [j for j in _jobs.values() if j["status"] in ("queued", "running")]
    if sum(j["key"] == rec["id"] for j in active) >= JOBS_PER_KEY:
        raise HTTPException(429, f"{JOBS_PER_KEY} lessons already waiting or running for this key")
    if len(active) >= JOBS_TOTAL:
        raise HTTPException(503, "busy, please try again later")
    jid = secrets.token_hex(8)
    WORK.mkdir(parents=True, exist_ok=True)
    os.chmod(WORK, 0o700)
    L = WORK / jid
    L.mkdir(mode=0o700)
    video = L / ("video" + (Path(file.filename or "").suffix.lower()[:6] or ".mp4"))
    n = 0
    try:
        with open(video, "wb") as f:
            while chunk := await file.read(4 << 20):
                n += len(chunk)
                if n > MAX_VIDEO_MB << 20:
                    raise HTTPException(413, f"file larger than {MAX_VIDEO_MB} MB")
                f.write(chunk)
        if n == 0:
            raise HTTPException(400, "empty file")
    except HTTPException:
        shutil.rmtree(L, ignore_errors=True)
        raise
    _jobs[jid] = {"status": "queued", "key": rec["id"], "progress": 0.0, "step": "waiting", "created": time.time(),
                  "ip": client_ip(request.headers, request.client)}
    asyncio.create_task(_lesson_job(jid, video, rec))
    return JSONResponse({"job_id": jid, "status": "queued", "poll": f"/v1/jobs/{jid}"}, status_code=202)


def _reap():
    now = time.time()
    for k in [k for k, j in _jobs.items() if j.get("done_t") and now - j["done_t"] > JOB_TTL_S]:
        _jobs.pop(k, None)


@app.get("/v1/jobs/{jid}", dependencies=DOCS_KEY)
def job(jid: str, request: Request):
    rec = check(key_of(request.headers, request.query_params))
    if rec is None:
        raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
    if jid not in _jobs or _jobs[jid]["key"] != rec["id"]:
        raise HTTPException(404, "no such job (results are kept for 1 hour)")
    j = _jobs[jid]
    v = {"job_id": jid, "status": j["status"], "step": j.get("step"), "progress": j["progress"]}
    if j["status"] == "done":
        v.update(j["result"])
    if j["status"] == "failed":
        bad = any(s in j["error"] for s in ("no video stream", "Invalid data", "ffmpeg failed"))
        return JSONResponse({**v, "error": j["error"]}, status_code=400 if bad else 500)
    return v


@app.get("/v1/health")
def health():
    return {"ok": True, "vlm_loaded": _vlm["model"] is not None, "lessons_running":
            sum(j["status"] == "running" for j in _jobs.values())}


@app.get("/v1/services", dependencies=DOCS_KEY)
async def services(request: Request):
    """the services a lesson needs, and whether this server can reach them now"""
    auth(request)
    return {"asr": {"url": ASR_URL, "up": await service_up(ASR_URL), "used_for": "speech, lang=auto"},
            "ocr": {"url": OCR_URL, "up": await service_up(OCR_URL), "used_for": "board hints, mode=board"},
            "vlm": {"model": VLM_BASE, "adapter": Path(VLM_ADAPTER).name, "loaded": _vlm["model"] is not None,
                    "used_for": "board reading, in this service (POST /v1/board/read)"}}


@app.get("/v1/models", dependencies=DOCS_KEY)
def models(request: Request):
    rec = auth(request)
    return {**INFO, "limits": {"requests_per_minute": rec["rpm"], "minutes_of_video_per_day": rec["minutes_per_day"],
                               "video_max_mb": MAX_VIDEO_MB, "image_max_mb": MAX_IMAGE_MB}}


@app.on_event("startup")
async def _startup():
    global _lesson_sem
    _vlm["lock"] = asyncio.Lock()
    _lesson_sem = asyncio.Semaphore(1)  # one lesson at a time: it uses most of the CPU and the GPU
    await asyncio.to_thread(_load_vlm)
    from PIL import Image  # one warm-up read: the first generation compiles GPU kernels (about a minute)
    await asyncio.to_thread(vlm_read, Image.new("RGB", (640, 360), (40, 60, 50)))


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7868)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--allow", default=os.environ.get("ALLOW_FROM", ""),
                    help="comma list of proxy IPs or ranges (a.b.c.d/n) allowed to connect besides this server")
    a = ap.parse_args()
    ALLOW.update(x for x in a.allow.split(",") if x and "/" not in x)
    NETS.extend(ipaddress.ip_network(x, strict=False) for x in a.allow.split(",") if "/" in x)
    print(f"allowed to connect: {sorted(ALLOW)} {[str(n) for n in NETS]}", flush=True)
    uvicorn.run(Gatekeeper(app), host=a.host, port=a.port, access_log=False)


if __name__ == "__main__":
    main()
