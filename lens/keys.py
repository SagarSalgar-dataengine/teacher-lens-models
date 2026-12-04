"""API keys for the private Teacher Lens API (lens/api.py). Same design as the OCR and speech API keys.

A key is shown ONCE when it is made; only its SHA-256 hash is stored (api/keys.json, owner-only permissions), so a
copy of the file does not give access. Each key has a name (who it is for), a request limit per minute and a limit on
minutes of lesson video per day. Revoking takes effect on the next request (the server re-reads the file when it changes).

  ~/uns/bin/python -m lens.keys add "Name of person" [--rpm 30] [--minutes_per_day 300] [--save FILE]
  ~/uns/bin/python -m lens.keys list
  ~/uns/bin/python -m lens.keys revoke KEY_ID
"""
import argparse
import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "api" / "keys.json"
PREFIX = "sk_lens_"
_lock = threading.Lock()
_cache = {"mtime": None, "by_hash": {}}


def _hash(key):
    return hashlib.sha256(key.encode()).hexdigest()


def _read():
    if not FILE.exists():
        return []
    return json.loads(FILE.read_text())


def _write(rows):
    FILE.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(FILE.parent, 0o700)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    os.chmod(tmp, 0o600)
    tmp.replace(FILE)


def check(key):
    """key -> its record (dict) if valid and not revoked, else None"""
    if not key or not key.startswith(PREFIX):
        return None
    with _lock:
        m = FILE.stat().st_mtime_ns if FILE.exists() else None
        if m != _cache["mtime"]:
            _cache["by_hash"] = {r["hash"]: r for r in _read()}
            _cache["mtime"] = m
        r = _cache["by_hash"].get(_hash(key))
    if r is None or r.get("revoked"):
        return None
    return r


def add(name, rpm, minutes_per_day):
    key = PREFIX + secrets.token_urlsafe(32)
    rows = _read()
    kid = secrets.token_hex(4)
    rows.append({"id": kid, "name": name, "hash": _hash(key), "rpm": rpm, "minutes_per_day": minutes_per_day,
                 "created": time.strftime("%Y-%m-%d %H:%M"), "revoked": False})
    _write(rows)
    return kid, key


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("name")
    a.add_argument("--rpm", type=int, default=30, help="requests per minute")
    a.add_argument("--minutes_per_day", type=int, default=300, help="minutes of lesson video per day (GPU time)")
    a.add_argument("--save", default="", help="write the key to this file (owner-only) instead of printing it")
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("id")
    x = ap.parse_args()
    if x.cmd == "add":
        kid, key = add(x.name, x.rpm, x.minutes_per_day)
        if x.save:
            p = Path(x.save)
            p.write_text(key + "\n")
            os.chmod(p, 0o600)
            print(f"key {kid} for {x.name!r} saved to {p} (keep it secret; it is not stored anywhere else)")
        else:
            print(f"key id {kid} for {x.name!r}. Copy the key now; it cannot be shown again:\n{key}")
    elif x.cmd == "list":
        for r in _read():
            print(f"{r['id']}  {'REVOKED' if r['revoked'] else 'active '}  {r['created']}  rpm={r['rpm']}"
                  f"  video-min/day={r['minutes_per_day']}  {r['name']}")
    else:
        rows = _read()
        hit = [r for r in rows if r["id"] == x.id]
        if not hit:
            raise SystemExit(f"no key with id {x.id}")
        hit[0]["revoked"] = True
        _write(rows)
        print(f"revoked {x.id} ({hit[0]['name']})")


if __name__ == "__main__":
    main()
