"""Board tracker v2: every frame (2 per second), the teacher masked out, light changes ignored, every piece of
writing and every erase recorded with its time, position and order.

  python -m lens.board2 VIDEO OUTDIR [--fps 2]        (uns venv: torch + torchvision; ffmpeg)
-> OUTDIR/board_v2/state_XX.jpg, states.json (same format as lens/board.py), events.json, write_XX.jpg

Why v1 (lens/board.py) failed, and what is done instead:
  v1 took a per-pixel median over 24 s: a teacher who stands still for more than 12 s became "board", writing that
  stayed less than 12 s was lost, and a light change looked like ink disappearing (a false erase).
  1. People: a person segmentation model (lens/person.py) marks the teacher in every frame; those pixels (plus a
     margin for the hand and chalk) are simply NOT LOOKED AT. The board memory keeps what it last saw there, so a
     teacher standing still for minutes changes nothing.
  2. Light: chalk is measured as contrast against the local board shade, (pixel - shade) / shade, which does not
     change when the whole room gets darker or brighter. A step where the board brightness jumps by more than 15%
     is also marked as a light change and cannot start an erase.
  3. Writing / erasing: a pixel becomes ink after being seen as ink in 2 visible frames in a row (1 s), and stops
     being ink after 3 visible frames without it (1.5 s): quick writing is kept, single noisy frames are not.
  4. Events: new ink close in place and time is one "write" event (a word / line being written); removed ink is
     one "erase" event. Each has start / end time, box on the board, a position word (top-left ...) and its order.
  5. Board states: the board as it was just before each erase, and at the end, with the teacher never painted in:
     pixels never seen are filled with the board colour and counted ("unseen").
"""
import argparse
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lens.board import board_box  # noqa: E402

cv2.setNumThreads(4)
K_ON, K_OFF = 2, 3        # visible frames in a row to confirm new ink / to confirm it is gone
CONTRAST = 0.8            # chalk: at least 80% brighter than the local board shade ...
MIN_DIFF = 18             # ... and at least 18 grey levels brighter (very dark boards, sensor noise)
LIGHT_JUMP = 0.15         # board brightness change in one step that counts as a light change
WRITE_GAP_S, ERASE_GAP_S = 6.0, 4.0
MIN_EVENT_PX = 40
STATE_MIN_INK = 400


def probe(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return [int(v) for v in r.stdout.strip().split(",")[:2]]


def frames(video, fps, width, full=False):
    """frames at `width` (all tracking decisions); with full=True also the frame at the video's own size, used only
    for the saved board pictures: shrinking 1920 -> 1280 threw away a third of the chalk detail the readers need"""
    W0, H0 = probe(video)
    W, H = width, int(round(H0 * width / W0 / 2) * 2)
    w, h = (W0, H0) if full else (W, H)
    vf = f"fps={fps}" if full else f"fps={fps},scale={W}:{H}"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(video), "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    n = 0
    while True:
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
        if full:
            yield n / fps, cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), f
        else:
            yield n / fps, f
        n += 1
    p.wait()


def shade(g):
    """the board's own brightness without the writing: grey opening wider than a chalk stroke, then smoothed"""
    k = max(15, g.shape[1] // 60) | 1
    o = cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.GaussianBlur(o, (0, 0), k / 2)


def chalk(g):
    s = shade(g)
    return ((g - s) > MIN_DIFF) & ((g - s) / (s + 8) > CONTRAST)


def where(box, W, H):
    x, y, w, h = box
    cx, cy = (x + w / 2) / W, (y + h / 2) / H
    v = "top" if cy < 1 / 3 else "middle" if cy < 2 / 3 else "bottom"
    u = "left" if cx < 1 / 3 else "centre" if cx < 2 / 3 else "right"
    return f"{v}-{u}"


class Events:
    """groups pixels that changed into events: close in place (on the same line band) and in time"""

    def __init__(self, kind, gap, W, H):
        self.kind, self.gap, self.W, self.H = kind, gap, W, H
        self.open, self.done = [], []
        self.k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, W // 25) | 1, max(3, H // 80) | 1))

    def add(self, t, mask):
        if not mask.any():
            return []
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), self.k))
        started = []
        for j in range(1, n):
            x, y, w, h, _ = st[j]
            px = int((mask & (lab == j)).sum())  # small pieces count too (a line uncovered bit by bit)
            hit = None
            for e in self.open:
                ex, ey, ew, eh = e["box"]
                if self.kind == "write":
                    # the same line: overlapping in height by half of the smaller one, and close sideways
                    vy = min(ey + eh, y + h) - max(ey, y)
                    same = vy >= 0.5 * min(eh, h) and x < ex + ew + self.W // 20 and ex < x + w + self.W // 20
                else:
                    # one wipe: the duster moves over a region; pieces near each other in the same few seconds
                    m = self.W // 8
                    same = x < ex + ew + m and ex < x + w + m and y < ey + eh + m and ey < y + h + m
                if same:
                    hit = e
                    break
            if hit is None:
                if px < MIN_EVENT_PX:  # a few pixels may extend an event, never start one (noise, smear)
                    continue
                hit = {"type": self.kind, "t_start": t, "t_end": t, "box": [int(x), int(y), int(w), int(h)], "px": 0}
                self.open.append(hit)
                started.append(hit)
            ex, ey, ew, eh = hit["box"]
            x0, y0, x1, y1 = min(ex, x), min(ey, y), max(ex + ew, x + w), max(ey + eh, y + h)
            hit["box"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            hit["px"] += px
            hit["_step"] = hit.get("_step", 0) + px if hit.get("_t") == t else px
            hit["_t"] = t
            if hit["_step"] >= MIN_EVENT_PX // 2:  # only a real amount of change keeps an event open (not noise)
                hit["t_end"] = t
        return started

    def close(self, t, final=False):
        keep = []
        for e in self.open:
            if final or t - e["t_end"] > self.gap:
                if e["px"] >= MIN_EVENT_PX:  # an event is kept only when enough ink changed in total
                    e.pop("_step", None), e.pop("_t", None)
                    self.done.append(e)
            else:
                keep.append(e)
        closed = [e for e in self.open if e not in keep]
        self.open = keep
        return closed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("outdir")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--out", default="board_v2")
    ap.add_argument("--box", default="", help="x,y,w,h in --width pixels (default: found from the video)")
    a = ap.parse_args()
    od = Path(a.outdir) / a.out
    od.mkdir(parents=True, exist_ok=True)
    from lens.person import PersonMask
    pm = PersonMask()
    T0 = time.time()
    # 1. board area: median of frames every 10 s with people removed (a person never darkens / lightens the median)
    if a.box:
        x, y, w, h = [int(v) for v in a.box.split(",")]
    else:
        # about 40 frames over the lesson; a person's pixels are filled from the last frame where that spot was
        # free, then a plain median (8-bit, ~110 MB for 40 HD frames; a float NaN-median of every frame ran out
        # of memory on a 25 min lesson)
        W0, H0 = probe(a.video)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(a.video)], capture_output=True, text=True).stdout.strip() or 600)
        samp, last = [], None
        for t, f in frames(a.video, min(1.0, 40 / dur), a.width):
            m = pm([f])[0]
            f = f.copy()
            if last is not None:
                f[m] = last[m]
            last = f
            samp.append(f)
        print(f"board search: {len(samp)} frames | {time.time() - T0:.0f}s", flush=True)
        med = np.median(np.stack(samp), 0).astype(np.uint8)
        del samp
        x, y, w, h = board_box(med)
    pad = 4
    x0, y0, x1, y1 = x + pad, y + pad, x + w - pad, y + h - pad
    BW, BH = x1 - x0, y1 - y0
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(15, BW // 40) | 1,) * 2)
    print(f"board {x0},{y0} {BW}x{BH} | {time.time() - T0:.0f}s", flush=True)
    mem = np.zeros((BH, BW, 3), np.float32)
    # board pictures for the readers at the video's own resolution: same decisions (masks from the tracking size),
    # and each visible pixel takes the CURRENT view (no averaging over frames: a 1 px camera shake blurred chalk)
    W0, H0 = probe(a.video)
    S = W0 / a.width
    hx0, hy0, hx1, hy1 = (int(round(v * S)) for v in (x0, y0, x1, y1))
    memH = np.zeros((hy1 - hy0, hx1 - hx0, 3), np.uint8)
    up = lambda m: cv2.resize(m.astype(np.uint8), (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_NEAREST).astype(bool)
    seen = np.zeros((BH, BW), bool)
    ink = np.zeros((BH, BW), bool)
    on = np.zeros((BH, BW), np.uint8)
    off = np.zeros((BH, BW), np.uint8)
    ring = deque(maxlen=K_OFF + 2)  # recent (t, board image, ink) to save the board as it was before an erase
    W_ev, E_ev = Events("write", WRITE_GAP_S, BW, BH), Events("erase", ERASE_GAP_S, BW, BH)
    states, lights = [], []
    last_level, ink_since, new_px, ref, prev = None, None, [0], [None], [None]
    batch, n, t_person = [], 0, 0.0

    def board_img(level=None):
        """the board memory (video resolution); in dim light brought back to the brightness of the start, so
        readers see one board; never-seen parts get the plain board colour"""
        im = memH.astype(np.float32)
        if level and ref[0]:
            im *= ref[0] / level
        if seen.any():
            bg = seen & ~ink
            im[~up(seen)] = np.median(im[up(bg)], 0) if bg.any() else 0
        return np.clip(im, 0, 255).astype(np.uint8)

    def save_state(t, img, ink_px):
        nonlocal ink_since
        name = f"state_{len(states):02d}.jpg"
        cv2.imwrite(str(od / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        states.append({"file": name, "t_from": round(min(t, ink_since) if ink_since is not None else t, 1), "t_to": round(t, 1),
                       "ink": int(ink_px), "unseen": round(float((~seen).mean()), 4)})
        ink_since, new_px[0] = None, 0
        print("state", states[-1], flush=True)

    def step(t, fr, person, frH):
        nonlocal last_level, ink_since
        cur = fr[y0:y1, x0:x1].astype(np.float32)
        hide = cv2.dilate(person[y0:y1, x0:x1].astype(np.uint8), grow).astype(bool)
        vis = ~hide
        vH = up(vis)
        memH[vH] = frH[hy0:hy1, hx0:hx1][vH]
        g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        obs = chalk(g)
        near = cv2.dilate(obs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # 1 px camera shake
        bgpx = vis & ~ink & ~near
        level = float(np.median(g[bgpx])) if bgpx.sum() > 500 else last_level
        # a light change: the SAME board pixels (seen now and in the last frame, no chalk) got brighter / darker
        # together; comparing whatever is visible would flag every move of the teacher (the board is unevenly lit)
        light = False
        if prev[0] is not None:
            pg, pvis = prev[0]
            both = bgpx & pvis
            if both.sum() > 500:
                ratio = float(np.median((g[both] + 1) / (pg[both] + 1)))
                light = abs(np.log(ratio)) > np.log(1 + LIGHT_JUMP)
        prev[0] = (g, bgpx)
        if light:
            lights.append(round(t, 1))
        last_level = level
        if ref[0] is None and level is not None and not light:
            ref[0] = level
        # board memory: what the board looks like where it can be seen (teacher pixels keep the last view)
        first = vis & ~seen
        mem[first] = cur[first]
        upd = vis & seen
        mem[upd] = 0.5 * mem[upd] + 0.5 * cur[upd]
        seen[vis] = True
        # ink confirmation
        on[vis & obs] = np.minimum(on[vis & obs] + 1, 250)
        on[vis & ~obs] = 0
        if not light:
            off[vis & ~near] = np.minimum(off[vis & ~near] + 1, 250)
        off[vis & near] = 0
        added = ~ink & (on >= K_ON)
        removed = ink & (off >= K_OFF)
        ink[added] = True
        ink[removed] = False
        on[removed] = 0
        off[added] = 0
        if added.any():
            new_px[0] += int(added.sum())
            if ink_since is None:
                ink_since = t
        W_ev.add(t, added)
        started = E_ev.add(t, removed)
        if started and len(ring) == ring.maxlen and E_ev.open and max(e["px"] for e in E_ev.open) >= MIN_EVENT_PX // 2:
            t_b, img_b, ink_b = ring[0]  # the board K_OFF+1 frames ago: before these pixels started to vanish
            if ink_b >= STATE_MIN_INK and new_px[0] >= MIN_EVENT_PX:  # something was written since the last state
                save_state(t_b, img_b, ink_b)
        W_ev.close(t)
        E_ev.close(t)
        ring.append((t, board_img(level), int(ink.sum())))

    for t, fr, frH in frames(a.video, a.fps, a.width, full=True):
        batch.append((t, fr, frH))
        if len(batch) == 8:
            t1 = time.time()
            ms = pm([f for _, f, _ in batch])
            t_person += time.time() - t1
            for (tt, ff, fh), m in zip(batch, ms):
                step(tt, ff, m, fh)
                n += 1
            batch = []
            if n % 400 == 0:
                print(f"{t:.0f}s video | ink {int(ink.sum())} | writes {len(W_ev.done) + len(W_ev.open)} "
                      f"erases {len(E_ev.done) + len(E_ev.open)} | {time.time() - T0:.0f}s", flush=True)
    if batch:
        ms = pm([f for _, f, _ in batch])
        for (tt, ff, fh), m in zip(batch, ms):
            step(tt, ff, m, fh)
            n += 1
    t_end = n / a.fps
    W_ev.close(t_end, final=True)
    E_ev.close(t_end, final=True)
    if ink.sum() >= STATE_MIN_INK:
        save_state(t_end, board_img(last_level), int(ink.sum()))
    final = board_img(last_level)
    ev = sorted(W_ev.done + E_ev.done, key=lambda e: (e["t_start"], e["box"][1], e["box"][0]))
    for i, e in enumerate(ev):
        e["order"] = i + 1
        e["where"] = where(e["box"], BW, BH)
        e["t_start"], e["t_end"] = round(e["t_start"], 1), round(e["t_end"], 1)
    (od / "states.json").write_text(json.dumps({"box": [int(x0), int(y0), int(BW), int(BH)], "width": a.width,
                                                "picture_box": [hx0, hy0, hx1 - hx0, hy1 - hy0], "picture_scale": S,
                                                "states": states}, indent=1))
    (od / "events.json").write_text(json.dumps({"fps": a.fps, "light_changes": lights, "events": ev,
                                                "frames": n, "seconds": round(time.time() - T0, 1),
                                                "person_s": round(t_person, 1)}, indent=1))
    cv2.imwrite(str(od / "final.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"DONE {n} frames, {len(states)} states, {sum(e['type'] == 'write' for e in ev)} writes, "
          f"{sum(e['type'] == 'erase' for e in ev)} erases, {len(lights)} light changes, {time.time() - T0:.0f}s "
          f"(person model {t_person:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
