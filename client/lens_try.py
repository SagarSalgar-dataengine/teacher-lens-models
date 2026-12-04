"""Try the Teacher Lens API. Python 3.8+, standard library only (nothing to install).

  export LENS_KEY=sk_lens_...                    (ask the service owner for a key)
  export LENS_URL=https://<your proxy>/lens        (or http://127.0.0.1:7868 on the server itself)

  python lens_try.py health
  python lens_try.py board board1.jpg [board2.jpg ...]   board pictures in order: the 2nd, 3rd ... are compared with the
                                                         last one read; unchanged boards are NOT sent to the VLM
  python lens_try.py lesson lesson.mp4 [--out result.json]   whole lesson video -> timeline (waits for the job)
"""
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

URL = os.environ.get("LENS_URL", "http://127.0.0.1:7868").rstrip("/")
KEY = os.environ.get("LENS_KEY", "")


def call(method, path, fields=None, file=None):
    h = {"Authorization": f"Bearer {KEY}"}
    body = None
    if file or fields:
        b = uuid.uuid4().hex
        parts = []
        for k, v in (fields or {}).items():
            parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        if file:
            ct = mimetypes.guess_type(file)[0] or "application/octet-stream"
            with open(file, "rb") as f:
                parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{os.path.basename(file)}"\r\n'
                             f"Content-Type: {ct}\r\n\r\n".encode() + f.read() + b"\r\n")
        parts.append(f"--{b}--\r\n".encode())
        body = b"".join(parts)
        h["Content-Type"] = f"multipart/form-data; boundary={b}"
    req = urllib.request.Request(URL + path, data=body, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{e.code}: {e.read().decode(errors='replace')[:400]}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("health", "board", "lesson"):
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "health":
        print(json.dumps(call("GET", "/v1/health"), indent=1))
        if KEY:
            print(json.dumps(call("GET", "/v1/services"), indent=1))
        return
    if not KEY:
        sys.exit("set LENS_KEY first")
    if cmd == "board":
        session = uuid.uuid4().hex[:12]  # one session = one board being watched
        for p in sys.argv[2:]:
            r = call("POST", "/v1/board/read", {"session": session}, p)
            print(f"--- {p}: {r['status']} (VLM run: {r['vlm_run']}, {r['compute_s']} s)")
            print(r["text"])
        return
    args = sys.argv[2:]
    out = args[args.index("--out") + 1] if "--out" in args else "lesson_result.json"
    j = call("POST", "/v1/lesson", file=args[0])
    print("job", j["job_id"], "- processing (a 40-minute lesson takes about 10-20 minutes)")
    while True:
        time.sleep(10)
        v = call("GET", f"/v1/jobs/{j['job_id']}")
        print(f"  {v['status']:8s} {v.get('step') or ''} {int(100 * v.get('progress', 0))}%", flush=True)
        if v["status"] in ("done", "failed"):
            break
    if v["status"] == "failed":
        sys.exit(v.get("error"))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(v, f, ensure_ascii=False, indent=1)
    print(json.dumps(v["summary"], indent=1), "\nlatency", v["latency_s"])
    for s in v["timeline"][:15]:
        b = s.get("board_text", "").replace("\n", " / ")[:60]
        print(f"{s['start']:7.1f}s [{s['lang']}] {s['speech'][:70]}  | board: {s['board']} {b}")
    print("... full result in", out)


if __name__ == "__main__":
    main()
