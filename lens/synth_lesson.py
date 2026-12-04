"""Synthetic test lessons with a known answer, to measure a board tracker: a fixed camera, a board, a real
teacher cut-out (lens/sprites.py) who walks, writes, stands still in front of writing, wipes the board; quick
writing that is erased after a few seconds; the room light switched down and up again. Held-out board fonts.

  ~/uns/bin/python -m lens.synth_lesson OUTDIR --seed 0 [--sprites data/sprites]
-> OUTDIR/lesson.mp4 (10 fps, 1280x720), OUTDIR/gt.json, OUTDIR/gt_state_XX.png (clean board before each erase + end)

gt.json: {"box": board [x, y, w, h] in the frame, "lines": [{"id", "text", "box" (board px), "t_start", "t_end",
          "t_erase"}], "erases": [{"t_start", "t_end", "lines"}], "lights": [t], "still": [[t0, t1]],
          "states": [{"t", "file", "text"}]}
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FPS, FW, FH = 10, 1280, 720


class Lesson:
    def __init__(self, seed, sprites):
        import vlm.boardsynth as bs
        bs._init(1, True)  # test fonts and test sentences: never used for any training
        self.bs = bs
        self.rng = rng = np.random.default_rng(10_000 + seed)
        self.bx, self.by = int(rng.integers(120, 200)), int(rng.integers(20, 50))
        self.bw, self.bh = int(rng.integers(900, 1000)), int(rng.integers(400, 450))
        self.kind = rng.choice(["black", "green"])
        col = [rng.uniform(25, 45)] * 3 if self.kind == "black" else [rng.uniform(40, 60), rng.uniform(65, 90), rng.uniform(40, 55)]
        sh = cv2.resize(rng.normal(0, 1, (6, 10)).astype(np.float32), (self.bw, self.bh), interpolation=cv2.INTER_CUBIC)
        self.base = np.float32(col)[None, None] + sh[..., None] * rng.uniform(3, 7)
        room = np.ones((FH, FW, 3), np.float32) * np.float32([150, 160, 168]) + rng.normal(0, 3, (FH, FW, 1)).astype(np.float32)
        room[self.by + self.bh + 60:] = np.float32([60, 80, 110])  # desks
        cv2.rectangle(room, (self.bx - 8, self.by - 8), (self.bx + self.bw + 8, self.by + self.bh + 8), (90, 110, 130), -1)
        self.room = room
        self.sprites = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in sorted(Path(sprites).glob("*.png"))]
        assert self.sprites, f"no teacher cut-outs in {sprites} (run lens.sprites)"
        self.alpha = np.zeros((self.bh, self.bw), np.float32)    # chalk on the board, 0..1
        self.inkcol = np.zeros((self.bh, self.bw, 3), np.float32)
        self.lines, self.erases, self.lights, self.still, self.states = [], [], [], [], []
        self.t = 0.0
        self.tx, self.sp = -300.0, 0   # teacher centre x (board px), sprite index
        self.gain, self.light_from, self.light_to, self.light_t = 1.0, 1.0, 1.0, (-1, -1)
        self.frames = []

    # ---------- writing material
    def make_line(self, x, y, maxw):
        bs, rng = self.bs, self.rng
        for _ in range(30):
            m, words = bs.render_text_line(bs.board_line(rng, rng.choice(["hi", "mr", "en"])), rng, int(rng.integers(30, 40)))
            if m is None:
                continue
            if m.shape[1] > maxw:
                cut = [w for w in words if w[1] <= maxw]
                if not cut:
                    continue
                m, words = m[:, :cut[-1][1] + 2], cut
            a = bs.chalk(m, rng, self.kind)
            text = " ".join(w for _, _, w in words)
            ys, xs = np.where(a > 0.2)
            tight = [x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
            L = {"id": len(self.lines), "text": text, "pos": [x, y, int(a.shape[1]), int(a.shape[0])], "box": tight, "a": a,
                 "col": np.float32([235, 235, 235]) + rng.uniform(-15, 10, 3), "t_start": None, "t_end": None, "t_erase": None}
            self.lines.append(L)
            return L
        raise RuntimeError("no line")

    # ---------- time
    def tick(self, teacher=True):
        self.frames.append((self.t, self.tx if teacher else None, self.sp))
        self.render()
        self.t += 1 / FPS

    def light(self, to, dur=1.0):
        self.light_from, self.light_to, self.light_t = self.gain, to, (self.t, self.t + dur)
        self.lights.append(round(self.t, 1))

    def walk(self, x, speed=None):
        speed = speed or self.rng.uniform(120, 220)
        x0 = self.tx
        n = max(1, int(abs(x - x0) / speed * FPS))
        if abs(x - x0) > 200:
            self.sp = int(self.rng.integers(len(self.sprites)))
        for k in range(n):
            self.tx = x0 + (x - x0) * (k + 1) / n
            self.tick()

    def wait(self, s, still=False):
        if still:
            self.still.append([round(self.t, 1), round(self.t + s, 1)])
        x = self.tx
        for _ in range(int(s * FPS)):
            self.tx = x + (self.rng.normal(0, 1) if still else self.rng.normal(0, 6))
            self.tick()
        self.tx = x

    def write(self, L, speed=None):
        speed = speed or self.rng.uniform(50, 90)
        x, y, w, h = L["pos"]
        self.walk(x + 60)
        L["t_start"] = round(self.t, 1)
        n = max(2, int(w / speed * FPS))
        for k in range(n):
            r = int(w * (k + 1) / n)
            a = L["a"][:, :r]
            reg = self.alpha[y:y + h, x:x + r]
            new = np.maximum(reg, a[:reg.shape[0], :reg.shape[1]])
            self.inkcol[y:y + h, x:x + r][new > reg] = L["col"]
            self.alpha[y:y + h, x:x + r] = new
            self.tx = x + r + 55 + self.rng.normal(0, 3)  # the hand is at the end of the writing, body just right
            self.tick()
        L["t_end"] = round(self.t, 1)

    def erase(self, lines, dur=None):
        dur = dur or self.rng.uniform(3, 6)
        x0 = min(L["box"][0] for L in lines)
        x1 = max(L["box"][0] + L["box"][2] for L in lines)
        y0 = max(0, min(L["box"][1] for L in lines) - 4)
        y1 = min(self.bh, max(L["box"][1] + L["box"][3] for L in lines) + 4)
        self.walk((x0 + x1) / 2)
        self.state_snapshot()
        e = {"t_start": round(self.t, 1), "lines": [L["id"] for L in lines]}
        n = int(dur * FPS)
        for k in range(n):  # the duster sweeps band by band, top to bottom, leaving a faint smear
            ya = y0 + (y1 - y0) * k // n
            yb = y0 + (y1 - y0) * (k + 1) // n
            reg = self.alpha[ya:yb, x0:x1]
            if reg.size == 0:
                self.tick()
                continue
            sm = cv2.blur(reg, (41, 5)) * 0.1
            self.alpha[ya:yb, x0:x1] = np.minimum(reg, sm)
            self.tx = (x0 + x1) / 2 + 120 * np.sin(k / 3)
            self.tick()
        for L in lines:
            L["t_erase"] = round(self.t, 1)
        e["t_end"] = round(self.t, 1)
        self.erases.append(e)

    def state_snapshot(self):
        vis = [L for L in self.lines if L["t_end"] is not None and L["t_erase"] is None]
        if not vis:
            return
        k = len(self.states)
        img = self.board()
        cv2.imwrite(str(self.out / f"gt_state_{k:02d}.png"), np.clip(img, 0, 255).astype(np.uint8))
        vis = sorted(vis, key=lambda L: (L["box"][0] > self.bw / 2, L["box"][1]))  # left column first, top down
        self.states.append({"t": round(self.t, 1), "file": f"gt_state_{k:02d}.png", "text": "\n".join(L["text"] for L in vis)})

    # ---------- picture
    def board(self):
        a = self.alpha[..., None]
        return self.base * (1 - a) + self.inkcol * a

    def render(self):
        t0, t1 = self.light_t
        if t0 <= self.t <= t1:
            self.gain = self.light_from + (self.light_to - self.light_from) * (self.t - t0) / max(1e-3, t1 - t0)
        elif self.t > t1:
            self.gain = self.light_to
        img = self.room.copy()
        img[self.by:self.by + self.bh, self.bx:self.bx + self.bw] = self.board()
        if self.frames[-1][1] is not None:
            s = self.sprites[self.sp]
            sc = self.bh * 1.05 / s.shape[0]
            s = cv2.resize(s, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            h, w = s.shape[:2]
            cx = int(self.bx + self.frames[-1][1])
            top = self.by + int(self.bh * 0.12)
            xa, xb = max(0, cx - w // 2), min(FW, cx - w // 2 + w)
            ya, yb = top, min(FH, top + h)
            if xb > xa:
                sp = s[:yb - ya, xa - (cx - w // 2):xb - (cx - w // 2)].astype(np.float32)
                al = sp[..., 3:] / 255
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - al) + sp[..., :3] * al
        yy, xx = np.mgrid[0:FH, 0:FW].astype(np.float32)
        g = self.gain * (1 + (1 - self.gain) * 0.6 * (xx / FW - 0.5))  # dimmer light is also uneven (one window side)
        img = img * g[..., None] + self.rng.normal(0, 2.5, (FH, FW, 1)).astype(np.float32)
        self.pipe.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())

    def run(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.pipe = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{FW}x{FH}",
                                      "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                                      str(self.out / "lesson.mp4")], stdin=subprocess.PIPE)
        rng, bw, bh = self.rng, self.bw, self.bh
        half = bw // 2
        left = [self.make_line(int(rng.integers(15, 40)), 20 + i * 60, half - 60) for i in range(3)]
        self.tick(teacher=False)
        self.wait(2)
        for L in left:
            self.write(L)
            self.wait(rng.uniform(0.5, 2))
        # standing still for a minute in front of the writing (v1 painted such a teacher into the board)
        self.walk(left[1]["box"][0] + rng.uniform(80, 200))
        self.wait(rng.uniform(25, 35), still=True)
        self.light(rng.uniform(0.55, 0.7), rng.uniform(0.3, 1.5))   # lights switched off: nothing was erased
        self.wait(rng.uniform(25, 35), still=True)
        # quick writing: written, then wiped a few seconds later
        q = self.make_line(half + int(rng.integers(20, 60)), 20, half - 80)
        self.write(q)
        self.wait(rng.uniform(3, 6))
        self.erase([q], dur=rng.uniform(1.5, 2.5))
        right = [self.make_line(half + int(rng.integers(20, 60)), 20 + i * 60, half - 80) for i in range(2)]
        for L in right:
            self.write(L)
            self.wait(rng.uniform(0.5, 2))
        self.light(1.0, rng.uniform(0.3, 1.5))                     # lights on again
        self.wait(rng.uniform(4, 8))
        more = [self.make_line(int(rng.integers(15, 40)), 20 + (3 + i) * 60, half - 60) for i in range(2)]
        for L in more:
            self.write(L)
            self.wait(rng.uniform(0.5, 2))
        self.erase(left + more)                                    # wipe the left side
        new = [self.make_line(int(rng.integers(15, 40)), 30 + i * 60, half - 60) for i in range(2)]
        for L in new:
            self.write(L)
            self.wait(rng.uniform(0.5, 2))
        self.walk(right[0]["box"][0] + rng.uniform(60, 200))
        self.wait(rng.uniform(30, 40), still=True)                 # standing still in front of the right side
        self.walk(bw + 400)                                         # leaves; the empty board at the end
        self.wait(4)
        self.state_snapshot()
        self.pipe.stdin.close()
        self.pipe.wait()
        gt = {"box": [self.bx, self.by, self.bw, self.bh], "duration": round(self.t, 1),
              "lines": [{k: v for k, v in L.items() if k not in ("a", "col")} for L in self.lines],
              "erases": self.erases, "lights": self.lights, "still": self.still, "states": self.states}
        (self.out / "gt.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        print("DONE", self.out, f"{self.t:.0f}s, {len(self.lines)} lines, {len(self.erases)} erases, {len(self.states)} states")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sprites", default=str(ROOT / "data" / "sprites"))
    a = ap.parse_args()
    Lesson(a.seed, a.sprites).run(a.out)


if __name__ == "__main__":
    main()
