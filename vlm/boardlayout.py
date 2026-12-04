"""Classroom boards laid out the way teachers actually use them (generic: nothing here comes from one lesson).

vlm/boardsynth.py writes independent lines one under another at the left edge. Real boards differ, and each
difference caused a reading error on a real lesson:
  - a WORKED SOLUTION: every line follows from the one before (x^2-x-6=0 -> (x-3)(x+2)=0 -> x=3, x=-2). A model
    that has only seen unrelated lines has no reason to prefer x-9 over x-8 when the chalk is unclear.
  - SIDE WORK: small helper sums to the right of a step ("-6", "-3 × 2"). They are separate written lines; a model
    that never saw them glues them onto the step ("x^2-x-6=0 -6").
  - numbered problems in many styles ("1)", "Q.2", "(ii)", "२."), a date in a corner, two columns, a title.
  - EMPTY and nearly empty boards (only a date, or only smudges of erased writing). Before this, every training
    board had writing, so a model asked about an empty board invented text.

Answer order (the convention every reader is trained and scored on): date / title first, then column by column,
top to bottom; a side note follows the line it stands next to. Every separately written piece is its own line.

The board, chalk, person in front, light and camera are boardsynth's (shared functions, so both generators draw
the same physics). Handwriting: boardsynth's fonts (test fonts stay unseen in training).

  python -m vlm.boardlayout --n 20000 --out data/board/layout_train --workers 8
  python -m vlm.boardlayout --n 400 --out data/eval/board_layout_test --test --workers 8
-> parquet {jpg, text, lang, lines} (same columns as boardsynth)
"""
import argparse
import math
import re
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from vlm import boardsynth as B

EMPTY_P, DATE_ONLY_P, SEED_OFFSET = 0.04, 0.04, 0  # set by --empty_share / --date_only_share / --seed_offset
DEVA = str.maketrans("0123456789", "०१२३४५६७८९")


# ---------------- maths as layout trees (boardsynth.math_img / latex format) ----------------
def T(s):
    """'x^2-3x' -> [("t","x"),("sup","2"),("t","-3x")]"""
    out = []
    for part in re.split(r"(\^\d+)", s):
        if not part:
            continue
        out.append(("sup", part[1:]) if part.startswith("^") else ("t", part))
    return out


def FR(a, b):
    return ("frac", T(str(a)) if not isinstance(a, list) else a, T(str(b)) if not isinstance(b, list) else b)


def term(c, v, first):
    """one term of a polynomial: term(-1,'x',False) -> '-x'; term(3,'',True) -> '3'"""
    if c == 0:
        return ""
    sign = ("-" if c < 0 else "") if first else ("-" if c < 0 else "+")
    a = abs(c)
    return f"{sign}{'' if (a == 1 and v) else a}{v}"


def poly(cs, x):
    """cs = [(coef, power)] -> 'ax^2+bx+c' (first non-zero term without '+')"""
    s, first = "", True
    for c, p in cs:
        v = "" if p == 0 else (x if p == 1 else f"{x}^{p}")
        t = term(c, v, first)
        if t:
            s, first = s + t, False
    return s or "0"


def nz(rng, lo, hi):
    while True:
        v = int(rng.integers(lo, hi + 1))
        if v:
            return v


def frac_or_int(n, d):
    g = math.gcd(n, d)
    n, d = n // g, d // g
    if d < 0:
        n, d = -n, -d
    return T(str(n)) if d == 1 else ([("t", "-")] + [FR(-n, d)] if n < 0 else [FR(n, d)])


def quad_factor(rng, x):
    """splitting the middle term: (x+p)(ax+q) = ax^2+(ap+q)x+pq"""
    for _ in range(20):
        a = int(rng.choice([1, 1, 1, 2, 3]))
        p, q = nz(rng, -9, 9), nz(rng, -9, 9)
        b, c = a * p + q, p * q
        if b:
            break
    A = "" if a == 1 else str(a)
    steps = [T(poly([(a, 2), (b, 1), (c, 0)], x) + "=0"),
             T(poly([(a, 2)], x) + term(a * p, x, False) + term(q, x, False) + term(c, "", False) + "=0"),
             T(f"{A}{x}({x}{p:+d}){q:+d}({x}{p:+d})=0"),
             T(f"({x}{p:+d})({A}{x}{q:+d})=0"),
             T(f"{x}{p:+d}=0") + [("t", " or ")] + T(f"{A}{x}{q:+d}=0") if rng.random() < 0.3 else T(f"{x}{p:+d}=0, {A}{x}{q:+d}=0"),
             T(f"{x}={-p}, {x}=") + frac_or_int(-q, a)]
    side = {0: [T(str(a * c)), T(f"{a * p}×{q}")]} if rng.random() < 0.8 else {}
    return steps, side


def quad_formula(rng, x):
    for _ in range(50):
        a, b, c = nz(rng, 1, 5), nz(rng, -15, 15), nz(rng, -20, 20)
        D = b * b - 4 * a * c
        if D > 0:
            break
    steps = [T(poly([(a, 2), (b, 1), (c, 0)], x) + "=0"),
             T(f"a={a}, b={b}, c={c}"),
             T("D=b^2-4ac"),
             T(f"=({b})^2-4×{a}×({c})"),
             T(f"={D}"),
             [("t", f"{x}=")] + [FR([("t", "-b±"), ("sqrt", T("D"))], "2a")],
             [("t", f"{x}=")] + [FR([("t", f"{-b}±"), ("sqrt", T(str(D)))], str(2 * a))]]
    r = math.isqrt(D)
    if r * r == D:
        steps.append(T(f"{x}=") + frac_or_int(-b + r, 2 * a) + T(f", {x}=") + frac_or_int(-b - r, 2 * a))
    return steps, {}


def linear(rng, x):
    a, sol, b = nz(rng, 2, 9), int(rng.integers(-10, 11)), nz(rng, -20, 20)
    c = a * sol + b
    steps = [T(f"{a}{x}{b:+d}={c}"), T(f"{a}{x}={c}{-b:+d}"), T(f"{a}{x}={c - b}")]
    if rng.random() < 0.5:
        steps.append(T(f"{x}=") + [FR(c - b, a)])
    steps.append(T(f"{x}={sol}"))
    return steps, {}


def fractions(rng, x):
    b, d = int(rng.integers(2, 10)), int(rng.integers(2, 10))
    a, c = int(rng.integers(1, b)), int(rng.integers(1, d))
    op = "+" if rng.random() < 0.6 else "-"
    n = a * d + c * b if op == "+" else a * d - c * b
    steps = [[FR(a, b), ("t", op), FR(c, d)],
             [("t", "=")] + [FR(a * d, b * d), ("t", op), FR(c * b, b * d)],
             [("t", "=")] + [FR(n, b * d)]]
    g = math.gcd(abs(n), b * d)
    if g > 1 and n:
        steps.append([("t", "=")] + frac_or_int(n, b * d))
    return steps, {}


FORMS = [  # (formula, variables, value function, unit) -- school formulas, numbers drawn fresh every time
    ("A=l×b", "lb", lambda v: v["l"] * v["b"], "cm^2"),
    ("P=2(l+b)", "lb", lambda v: 2 * (v["l"] + v["b"]), "cm"),
    ("v=u+at", "uat", lambda v: v["u"] + v["a"] * v["t"], "m/s"),
    ("F=m×a", "ma", lambda v: v["m"] * v["a"], "N"),
    ("V=I×R", "IR", lambda v: v["I"] * v["R"], "V"),
    ("A=b×h", "bh", lambda v: v["b"] * v["h"], "cm^2"),
    ("W=F×s", "Fs", lambda v: v["F"] * v["s"], "J"),
]


def substitute(rng, x):
    f, vs, fn, unit = FORMS[int(rng.integers(len(FORMS)))]
    v = {k: int(rng.integers(1, 25)) for k in vs}
    lhs, rhs = f.split("=")
    sub = rhs
    for k in vs:
        sub = sub.replace(k, "{" + k + "}")
    sub = re.sub(r"(\d|\})(\{)", r"\1×\2", sub)  # at -> a×t once numbers are in
    sub = re.sub(r"\}(\{)", r"}×\1", sub)
    sub = sub.replace("{", "").replace("}", "")
    for k in vs:
        sub = sub.replace(k, str(v[k]))
    gv = [T(f"{k}={v[k]}") for k in vs]
    steps = [T(", ".join(f"{k}={v[k]}" for k in vs))] if rng.random() < 0.5 else []
    steps += [T(f), T(f"{lhs}={sub}"), T(f"{lhs}={fn(v)}" + (f" {unit}" if rng.random() < 0.5 else ""))]
    side = {}
    if rng.random() < 0.3 and len(gv) > 1:
        side = {len(steps) - 1: gv[:1]}
    return steps, side


PROBLEMS = [(quad_factor, 3), (quad_formula, 2), (linear, 2), (fractions, 1.5), (substitute, 2)]


def marker(rng, k, lang):
    m = str(rng.choice(["{n})", "{n}.", "Q.{n}", "({n})", "({r})", "Ex.{n}"]))
    r = ["i", "ii", "iii", "iv", "v", "vi"][min(k, 5)]
    s = m.format(n=k + 1, r=r)
    if lang in ("hi", "mr") and rng.random() < 0.4 and "Q" not in s and "Ex" not in s and "(" + r not in s:
        s = s.translate(DEVA)
    return s


def date_text(rng, lang):
    d, m, y = int(rng.integers(1, 29)), int(rng.integers(1, 13)), int(rng.integers(2022, 2030))
    sep = str(rng.choice(["/", "-", "."]))
    dd = f"{d:02d}{sep}{m:02d}{sep}{y}" if rng.random() < 0.7 else f"{d}{sep}{m}{sep}{y % 100:02d}"
    if lang in ("hi", "mr") and rng.random() < 0.4:
        return f"दिनांक: {dd.translate(DEVA) if rng.random() < 0.5 else dd}"
    return f"{rng.choice(['Date:', 'Date -', 'Date', 'DATE:'])} {dd}"


# ---------------- rendering one written piece ----------------
def render_math(nodes, rng, size, prefix=None):
    """-> (mask, answer text) for one maths line; prefix (problem number) in a handwriting font next to it"""
    lf = B.S["latin_fonts"][rng.integers(len(B.S["latin_fonts"]))]
    m, _ = B.math_img(nodes, lf, size)
    if m is None:
        return None, None
    text = B.latex(nodes)
    if prefix:
        pm, _ = B.render_text_line(prefix, rng, size)
        if pm is None:
            return None, None
        gap = int(size * rng.uniform(0.4, 0.9))
        h = max(pm.shape[0], m.shape[0])
        out = np.zeros((h, pm.shape[1] + gap + m.shape[1]), np.uint8)
        out[(h - pm.shape[0]) // 2:(h - pm.shape[0]) // 2 + pm.shape[0], :pm.shape[1]] = pm
        out[(h - m.shape[0]) // 2:(h - m.shape[0]) // 2 + m.shape[0], pm.shape[1] + gap:] = m
        m, text = out, prefix + " " + text
    return B.wobble(m, rng), text


def make(i):
    rng = np.random.default_rng(i + 7 * 10**9 + SEED_OFFSET + (10**9 if B.S["test"] else 0))
    kind, W, H, img, inks = B.background(rng)
    lang = str(rng.choice(["hi", "mr", "en"], p=[0.35, 0.35, 0.3]))
    cam = rng.uniform(0.45, 0.85)
    size = max(int(rng.integers(44, 90)), int(24 / (cam * 1280 / W)))
    main_ink = inks[int(rng.integers(len(inks)))]
    units = []  # (mask, text, x, y) in answer order

    def fits(m, x, y, x_max):
        return m is not None and x + m.shape[1] <= x_max and y + m.shape[0] <= H - 15 and x >= 5 and y >= 5

    mode = rng.random()
    if mode >= EMPTY_P:  # nothing written at all (only old smudges): the answer is ""
        if rng.random() < 0.75:
            m, words = B.render_text_line(date_text(rng, lang), rng, int(size * rng.uniform(0.7, 0.95)))
            if m is not None:
                right = rng.random() < 0.6
                x = W - m.shape[1] - int(rng.integers(30, 120)) if right else int(rng.integers(20, 120))
                if fits(m, x, 20, W):
                    units.append((m, words, x, int(rng.integers(15, 50)), "date"))
    if mode >= EMPTY_P + DATE_ONLY_P:  # otherwise only the date (or nothing): a nearly empty board
        y0 = max([u[3] + u[0].shape[0] for u in units], default=10) + int(size * 0.4)
        if rng.random() < 0.3:
            t = B.board_line(rng, lang)
            m, words = B.render_text_line(t, rng, int(size * 1.15))
            x = int(rng.integers(40, max(41, W // 3)))
            if m is not None and fits(m, x, y0, W - 20):
                units.append((m, words, x, y0, "text"))
                y0 += int(m.shape[0] * 1.2)
        ncol = 2 if rng.random() < 0.4 else 1
        colw = (W - 60) // ncol
        x_var = str(rng.choice(["x", "x", "x", "y", "m", "a", "p"]))
        k = 0
        for c in range(ncol):
            cx, y = 30 + c * colw + int(rng.integers(0, 60)), y0
            while True:
                gen = [g for g, _ in PROBLEMS][rng.choice(len(PROBLEMS), p=np.array([w for _, w in PROBLEMS]) / sum(w for _, w in PROBLEMS))]
                steps, side = gen(rng, x_var if gen is not substitute else "")
                # teachers stop mid-solution when the lesson moves on or the board fills
                n = len(steps) if rng.random() < 0.85 else int(rng.integers(1, len(steps) + 1))
                block, yy, ok = [], y, True
                for si, st in enumerate(steps[:n]):
                    s = int(size * rng.uniform(0.88, 1.08))
                    pre = marker(rng, k, lang) if si == 0 and rng.random() < 0.8 else None
                    m, t = render_math(st, rng, s, pre)
                    indent = 0 if si == 0 else int(size * rng.uniform(0, 1.2))
                    if not fits(m, cx + indent, yy, 30 + (c + 1) * colw):
                        ok = si > 0
                        break
                    block.append((m, t, cx + indent, yy, "math"))
                    xe = cx + indent + m.shape[1]
                    for sd in side.get(si, []):  # helper sums to the right of this step, smaller
                        sm, stt = render_math(sd, rng, int(s * rng.uniform(0.6, 0.8)))
                        sx = xe + int(size * rng.uniform(0.8, 2.5))
                        sy = yy + int(rng.integers(-size // 3, size // 3 + 1))
                        if fits(sm, sx, sy, 30 + (c + 1) * colw if ncol > 1 else W - 20):
                            block.append((sm, stt, sx, sy, "side"))
                            xe = sx + sm.shape[1]
                    yy += int(m.shape[0] * rng.uniform(0.95, 1.25))
                if not ok or not block:
                    break
                units += block
                y, k = yy + int(size * rng.uniform(0.3, 0.9)), k + 1
                if rng.random() < 0.25:
                    break  # a board with space left over
    # draw: chalk / marker, answer order = list order
    placed, line_ink = [], {}
    for li, (m, t, x, y, what) in enumerate(units):
        a = B.chalk(m, rng, kind)
        ink = np.array(main_ink if rng.random() < 0.8 else inks[int(rng.integers(len(inks)))], np.float32)
        ink = ink + rng.uniform(-15, 15, 3)
        reg = img[y:y + a.shape[0], x:x + a.shape[1]]
        a = a[:reg.shape[0], :reg.shape[1]]
        reg += (ink - reg) * (a[..., None] * rng.uniform(0.7, 1.0))
        rows = np.where(m.max(1) > 0)[0]
        line_ink[li] = (x, y, m[:reg.shape[0], :reg.shape[1]] > 64)
        if isinstance(t, list):  # a text line (date, title): word by word (a person may hide single words)
            for x0, x1, w in t:
                placed.append((li, w, (x + x0, y + rows[0], x + x1, y + rows[-1])))
        else:  # a maths line is one unit: half an equation is another equation
            placed.append((li, t, (x, y + rows[0], x + m.shape[1], y + rows[-1])))
    return B.finish(img, rng, kind, inks, placed, line_ink, W, H, lang, cam, allow_empty=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="held-out fonts and corpus lines")
    ap.add_argument("--extra_fonts", action="store_true", help="training only: + fonts/board_extra")
    ap.add_argument("--empty_share", type=float, default=0.04, help="boards with nothing written (answer \"\")")
    ap.add_argument("--date_only_share", type=float, default=0.04, help="boards with only a date (or nothing)")
    ap.add_argument("--seed_offset", type=int, default=0, help="fresh boards, never overlapping another run")
    a = ap.parse_args()
    global EMPTY_P, DATE_ONLY_P, SEED_OFFSET
    if a.extra_fonts and a.test:
        raise SystemExit("--extra_fonts is for training data only (the test must use unseen fonts)")
    B.EXTRA_FONTS = a.extra_fonts
    EMPTY_P, DATE_ONLY_P, SEED_OFFSET = a.empty_share, a.date_only_share, a.seed_offset
    out = B.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, part = [], 0
    with Pool(a.workers, initializer=B._init, initargs=(1 if a.test else 0, a.test)) as pool:
        for r in pool.imap(make, range(a.n * 2), chunksize=16):
            if r:
                rows.append(r)
            if len(rows) == 2000:
                pd.DataFrame(rows).to_parquet(out / f"part-{part:05d}.parquet")
                rows, part = [], part + 1
            if part * 2000 + len(rows) >= a.n:
                break
    if rows:
        pd.DataFrame(rows).to_parquet(out / f"part-{part:05d}.parquet")
    print("DONE", out, part * 2000 + len(rows))


if __name__ == "__main__":
    main()
