"""Synthetic classroom boards (blackboard / greenboard / whiteboard) seen by a classroom camera, Hindi / Marathi /
English and mixed lines, from openly licensed material only (OFL handwriting fonts + the OCR project's Wikipedia
corpus). Built on the OCR project's handwriting renderer (per-syllable size / tilt / baseline jitter for Devanagari).

What a real board adds over handwriting on paper, and what is drawn here:
  chalk grain and broken strokes, faint traces of earlier erased writing, underlines / boxes / arrows / shapes,
  uneven light and glare, camera angle (perspective), distance (small text, blur), video compression, and a
  person standing in front of part of the board. Words hidden by the person are REMOVED from the answer, so the
  model learns to read only what is visible instead of guessing.

  python -m vlm.boardsynth --n 30000 --out data/board/train --workers 8
  python -m vlm.boardsynth --n 300 --out data/board/test --test --workers 8   (held-out fonts and sentences)
-> parquet {jpg, text, lang}; text = visible lines top to bottom, joined by "\\n"
"""
import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import regex
from PIL import Image, ImageDraw, ImageFont

OCR = Path.home() / "indic-doc-ocr"
sys.path.insert(0, str(OCR))
from ocr.charset import normalize  # noqa: E402
from ocr.handsynth import FONTS, LATIN_FONTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DEVA = ["Sumana-Regular.ttf", "Tillana-Medium.ttf"]
TEST_LATIN = ["ReenieBeanie.ttf", "Kristi-Regular.ttf", "GochiHand-Regular.ttf"]
FORMULAS = ["v = u + at", "a^2 + b^2 = c^2", "6CO2 + 6H2O -> C6H12O6 + 6O2", "F = m x a", "1/2 + 1/4 = 3/4",
            "E = mc^2", "H2O", "A = l x b", "P = 2(l + b)", "x + 5 = 12", "(a + b)^2 = a^2 + 2ab + b^2",
            "क्षेत्रफळ = लांबी x रुंदी", "चाल = अंतर / वेळ", "घनत्व = द्रव्यमान / आयतन", "3 x 4 = 12", "25 % = 1/4",
            "NaCl", "CO2", "pH = 7", "V = I x R", "१२ + ८ = २०", "२५ x ४ = १००"]
TERMS = ["photosynthesis", "chlorophyll", "energy", "cell", "atom", "force", "triangle", "fraction", "democracy",
         "equation", "oxygen", "carbon", "nucleus", "speed", "area", "volume", "India", "river", "climate", "Newton"]
S = {}


def _init(seed, test):
    cv2.setNumThreads(1)  # OpenCV would start its own threads in every worker and starve the GPU jobs
    random.seed(seed)
    S["test"] = test
    S["fonts"] = {}
    S["deva_fonts"] = TEST_DEVA if test else [f for f in FONTS if f not in TEST_DEVA]
    S["latin_fonts"] = TEST_LATIN if test else [f for f in LATIN_FONTS if f not in TEST_LATIN]
    if EXTRA_FONTS and not test:  # more handwriting styles for TRAINING only: the test fonts stay unseen
        extra = json.loads((OCR / "fonts/board_extra/USABLE.json").read_text())
        S["latin_fonts"] += ["board_extra/" + e["file"] for e in extra]
        S["deva_fonts"] += ["board_extra/" + e["file"] for e in extra if e.get("deva")]
    S["formulas"] = load_formulas(test) if CONTENT_P > 0 else []
    S["lines"] = {}
    for lang in ("hi", "mr", "en"):
        rows = []
        with open(OCR / f"data/corpus/{lang}.txt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= 400000:
                    break
                if (i % 10 == 9) != test:  # 1 line in 10 is test-only
                    continue
                t = " ".join(normalize(line).split())
                ok = t and (all(c.isascii() for c in t) if lang == "en" else any("ऀ" <= c <= "ॿ" for c in t))
                if ok and 2 <= len(t.split()) and len(t) < 300:
                    rows.append(t)
        S["lines"][lang] = rows


def font(name, size):
    k = (name, size)
    if k not in S["fonts"]:
        S["fonts"][k] = ImageFont.truetype(str(OCR / "fonts" / name), size)
    return S["fonts"][k]


CMAP = {}


def has_glyphs(f, text):
    """every character must be in the font's character table. (Checking for a drawn shape is not enough: a
    missing character is drawn as a box, which has a shape, and the answer would name a letter that is not there.)"""
    path = f.path if hasattr(f, "path") else None
    if path not in CMAP:
        from fontTools.ttLib import TTFont
        CMAP[path] = set(TTFont(path).getBestCmap())
    return all(ord(c) in CMAP[path] for c in text if not c.isspace() and c not in "\u200c\u200d")


def deva_word(word, f, rng):
    """one Devanagari word, white ink on black: each syllable with its own size, tilt and baseline"""
    asc, desc = f.getmetrics()
    H = int((asc + desc + 20) * 1.5) + 30   # room for enlarged, tilted syllables: nothing may be cut
    canvas = np.zeros((H, 60 + int(f.getlength(word) * 2.0) + 20 * len(word)), np.uint8)
    x = 10
    for cl in regex.findall(r"\X", word):
        w = int(f.getlength(cl)) + 20
        im = Image.new("L", (w, asc + desc + 20), 0)
        ImageDraw.Draw(im).text((10, 10), cl, font=f, fill=255)
        a = np.array(im)
        cols = np.where(a.max(0) > 0)[0]
        if not len(cols):
            if cl.strip("‌‍"):
                return None  # the font drew nothing for a real syllable
            continue
        a = a[:, cols[0]:cols[-1] + 1]
        s = rng.uniform(0.88, 1.12)
        a = cv2.resize(a, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))))
        M = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), rng.uniform(-5, 5), 1.0)
        a = cv2.warpAffine(a, M, (a.shape[1], a.shape[0]))
        y = int(15 + rng.normal(0, 2))
        h, ww = a.shape
        if x + ww >= canvas.shape[1] or y < 0 or y + h >= H:
            return None  # never drop a syllable silently: the answer would hold text the image does not
        canvas[y:y + h, x:x + ww] = np.maximum(canvas[y:y + h, x:x + ww], a)
        x += int(ww * rng.uniform(0.84, 1.02))
    return canvas[:, :x + 10]


def latin_word(word, f):
    w = int(f.getlength(word)) + 30
    im = Image.new("L", (w, int(f.size * 2.0)), 0)
    ImageDraw.Draw(im).text((10, int(f.size * 0.4)), word, font=f, fill=255)
    return np.array(im)


def wobble(g, rng):
    sh = rng.uniform(-0.25, 0.2)
    M = np.float32([[1, sh, (abs(sh) * g.shape[0] if sh < 0 else 0)], [0, 1, 0]])
    g = cv2.warpAffine(g, M, (g.shape[1] + int(abs(sh) * g.shape[0]) + 2, g.shape[0]))
    hh, ww = g.shape
    a = rng.uniform(0.8, 2.5)
    dx = cv2.GaussianBlur((rng.random((hh, ww)) * 2 - 1).astype(np.float32), (0, 0), 9) * a * 9
    dy = cv2.GaussianBlur((rng.random((hh, ww)) * 2 - 1).astype(np.float32), (0, 0), 9) * a * 9
    xs, ys = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
    return cv2.remap(g, xs + dx, ys + dy, cv2.INTER_LINEAR)


def board_line(rng, lang):
    """the text of one board line: a heading, a numbered point, a sentence piece, a formula or a mixed line"""
    r = rng.random()
    if r < 0.1:
        return FORMULAS[rng.integers(len(FORMULAS))]
    src = S["lines"][lang]
    words = src[rng.integers(len(src))].split()
    n = int(rng.integers(1, 7))
    s = int(rng.integers(0, max(1, len(words) - n + 1)))
    t = " ".join(words[s:s + n]).strip(",;:")
    if lang != "en" and rng.random() < 0.2:  # Marathi / Hindi line with an English subject term, as teachers write
        t = t + " (" + TERMS[rng.integers(len(TERMS))] + ")"
    if r > 0.85:
        num = str(int(rng.integers(1, 9)))
        if lang != "en" and rng.random() < 0.5:
            num = num.translate(str.maketrans("0123456789", "०१२३४५६७८९"))
        t = num + ". " + t
    return t


def render_text_line(text, rng, size):
    """returns (mask, [(x0, x1, word), ...]) for one line, white ink on black"""
    df = font(S["deva_fonts"][rng.integers(len(S["deva_fonts"]))], size)
    lf = font(S["latin_fonts"][rng.integers(len(S["latin_fonts"]))], int(size * rng.uniform(0.9, 1.1)))
    pieces, x = [], 0
    gap = int(size * rng.uniform(0.3, 0.6))
    for w in text.split(" "):
        deva = any("ऀ" <= c <= "ॿ" for c in w)
        f = df if deva else lf
        if not has_glyphs(f, w):
            return None, None
        m = deva_word(w, f, rng) if deva else latin_word(w, f)
        if m is None:
            return None, None
        cols = np.where(m.max(0) > 0)[0]
        if not len(cols):
            return None, None  # a word with no ink would still be in the answer
        m = m[:, cols[0]:cols[-1] + 1]
        pieces.append((x, m, w))
        x += m.shape[1] + gap
    if not pieces:
        return None, None
    H = max(m.shape[0] for _, m, _ in pieces)
    line = np.zeros((H, x), np.uint8)
    words = []
    for x0, m, w in pieces:
        y = (H - m.shape[0]) // 2
        line[y:y + m.shape[0], x0:x0 + m.shape[1]] = m
        words.append((x0, x0 + m.shape[1], w))
    return wobble(line, rng), words


MATH_P = 0.0  # share of template math lines (set by --math)
EXTRA_FONTS = False  # --extra_fonts: + fonts/board_extra/USABLE.json (google/fonts OFL / Apache handwriting)
SEED_OFFSET = 0  # --seed_offset: fresh boards (new layouts and lines) without repeating earlier runs
CONTENT_P = 0.0  # share of real formula lines from Wikipedia (vlm.content -> data/content/formulas.jsonl)


def load_formulas(test):
    """real formulas, split by formula: 1 in 10 is test-only (zlib hash, stable across runs)"""
    import zlib
    rows = []
    with open(ROOT / "data/content/formulas.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if (zlib.crc32(r["latex"].encode()) % 10 == 0) == test:
                rows.append(r)
    return rows


def render_formula_line(rng, size):
    """a real formula in handwriting; the answer is its canonical LaTeX (chemistry as \\ce{...})"""
    from vlm.texlayout import Unsupported, draw, latex, parse_chem, parse_tex
    for _ in range(8):
        r = S["formulas"][rng.integers(len(S["formulas"]))]
        try:
            tree = parse_chem(r["latex"]) if r["kind"] == "chem" else parse_tex(r["latex"])
            path = str(OCR / "fonts" / S["latin_fonts"][rng.integers(len(S["latin_fonts"]))])
            m, _ = draw(tree, path, size)
        except Unsupported:
            continue
        m = wobble(m, rng)
        if rng.random() < 0.25:
            ang = rng.uniform(4, 20)
            h, w = m.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            c, s_ = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(h * s_ + w * c), int(h * c + w * s_)
            M[0, 2] += nw / 2 - w / 2
            M[1, 2] += nh / 2 - h / 2
            m = cv2.warpAffine(m, M, (nw, nh))
        return m, [(0, m.shape[1], latex(tree))]
    return None, None


def num(rng, lo=1, hi=20):
    return int(rng.integers(lo, hi))


def sgn(v):
    return f"+{v}" if v >= 0 else f"-{-v}"


def math_line(rng):
    """one written math line as a small layout tree: ("t", s) | ("sup", s) | ("frac", a, b) | ("sqrt", a)"""
    x = str(rng.choice(["x", "x", "x", "y", "a", "m", "p"]))
    a, b, c = num(rng, 1, 6), num(rng, -20, 20), num(rng, -30, 30)
    r1, r2 = num(rng, -9, 10), num(rng, -9, 10)
    k = rng.integers(12)
    A = "" if a == 1 else str(a)
    if k == 0:   # ax^2 + bx + c = 0
        return [("t", f"{A}{x}"), ("sup", "2"), ("t", f"{sgn(b)}{x}{sgn(c)}=0")]
    if k == 1:   # splitting the middle term
        return [("t", f"{A}{x}"), ("sup", "2"), ("t", f"{sgn(-r1 * a)}{x}{sgn(-r2)}{x}{sgn(r1 * r2)}=0")]
    if k == 2:   # x(x-3)+2(x-3)=0
        return [("t", f"{x}({x}{sgn(-r1)}){sgn(-r2)}({x}{sgn(-r1)})=0")]
    if k == 3:   # (x-3)(x+2)=0
        return [("t", f"({x}{sgn(-r1)})({x}{sgn(-r2)})=0")]
    if k == 4:   # roots
        return [("t", f"{x}{sgn(-r1)}=0, {x}{sgn(-r2)}=0") if rng.random() < 0.5 else ("t", f"{x}={r1}, {x}={r2}")]
    if k == 5:   # coefficients
        return [("t", f"a={a}, b={b}, c={c}")]
    if k == 6:   # quadratic formula
        return [("t", f"{x}="), ("frac", [("t", "-b±"), ("sqrt", [("t", "b"), ("sup", "2"), ("t", "-4ac")])], [("t", "2a")])]
    if k == 7:   # 1/x + x = 2
        return [("frac", [("t", str(num(rng, 1, 9)))], [("t", x)]), ("t", f"+{x}={num(rng, 1, 9)}")]
    if k == 8:   # 4/3 x^2 - 2x - 1 = 0
        return [("frac", [("t", str(num(rng, 1, 9)))], [("t", str(num(rng, 2, 9)))]), ("t", x), ("sup", "2"),
                ("t", f"{sgn(b)}{x}{sgn(c)}=0")]
    if k == 9:   # 2 × x × x - 2 × x × 9
        return [("t", f"{a}×{x}×{x}{sgn(-a)}×{x}×{abs(r1) or 2}")]
    if k == 10:  # discriminant with numbers
        return [("t", "b"), ("sup", "2"), ("t", f"-4ac=({b})"), ("sup", "2"), ("t", f"-4×{a}×({c})")]
    return [("t", f"{x}="), ("frac", [("t", f"{-b}±"), ("sqrt", [("t", str(b * b - 4 * a * c))])], [("t", f"2×{a}")])]


def latex(nodes):
    out = []
    for n in nodes:
        if n[0] == "t":
            out.append(n[1].replace("×", "\\times ").replace("±", "\\pm "))
        elif n[0] == "sup":
            out.append("^{" + n[1] + "}")
        elif n[0] == "frac":
            out.append("\\frac{" + latex(n[1]) + "}{" + latex(n[2]) + "}")
        else:
            out.append("\\sqrt{" + latex(n[1]) + "}")
    return "".join(out)  # "\times " keeps its space: "\timesp" would be a different (unknown) command


def math_img(nodes, fname, size):
    """-> (white-on-black mask, baseline row); a small layout engine: powers raised, fractions stacked,
    square roots with a drawn radical sign"""
    parts = []
    for n in nodes:
        if n[0] in ("t", "sup"):
            f = font(fname, size if n[0] == "t" else int(size * 0.6))
            if not has_glyphs(f, n[1]):
                return None, None
            asc, desc = f.getmetrics()
            im = Image.new("L", (int(f.getlength(n[1])) + 12, asc + desc + 12), 0)
            ImageDraw.Draw(im).text((6, 6), n[1], font=f, fill=255)
            m, base = np.array(im), 6 + asc
            if n[0] == "sup":
                base += int(size * 0.45)
            parts.append((m, base))
        elif n[0] == "frac":
            (a, _), (b, _) = math_img(n[1], fname, int(size * 0.85)), math_img(n[2], fname, int(size * 0.85))
            if a is None or b is None:
                return None, None
            w = max(a.shape[1], b.shape[1]) + 16
            m = np.zeros((a.shape[0] + b.shape[0] + 10, w), np.uint8)
            m[:a.shape[0], (w - a.shape[1]) // 2:(w - a.shape[1]) // 2 + a.shape[1]] = a
            ly = a.shape[0] + 4
            cv2.line(m, (2, ly), (w - 3, ly), 255, max(2, size // 22))
            m[ly + 6:ly + 6 + b.shape[0], (w - b.shape[1]) // 2:(w - b.shape[1]) // 2 + b.shape[1]] = b
            parts.append((m, ly + int(size * 0.3)))
        else:
            inner, ib = math_img(n[1], fname, size)
            if inner is None:
                return None, None
            h, w = inner.shape
            rw = int(size * 0.6)
            m = np.zeros((h + 8, w + rw + 6), np.uint8)
            m[8:, rw:rw + w] = inner
            t = max(2, size // 22)
            pts = [(0, int(h * 0.65)), (rw // 3, int(h * 0.55)), (int(rw * 0.6), h + 4), (rw - 2, 4), (w + rw + 4, 4)]
            for p, q in zip(pts, pts[1:]):
                cv2.line(m, p, q, 255, t)
            parts.append((m, ib + 8))
    top = max(b for _, b in parts)
    bot = max(m.shape[0] - b for m, b in parts)
    W = sum(m.shape[1] for m, _ in parts)
    out = np.zeros((top + bot, W), np.uint8)
    x = 0
    for m, b in parts:
        out[top - b:top - b + m.shape[0], x:x + m.shape[1]] = np.maximum(out[top - b:top - b + m.shape[0], x:x + m.shape[1]], m)
        x += m.shape[1]
    cols = np.where(out.max(0) > 0)[0]
    return (out[:, cols[0]:cols[-1] + 1], top) if len(cols) else (None, None)


def render_math_line(rng, size):
    """-> (mask, [(0, width, latex)]): the whole line counts as one unit for occlusion"""
    nodes = math_line(rng)
    lf = S["latin_fonts"][rng.integers(len(S["latin_fonts"]))]
    m, _ = math_img(nodes, lf, size)
    if m is None:
        return None, None
    m = wobble(m, rng)
    if rng.random() < 0.35:  # teachers often write lines on a slant
        ang = rng.uniform(5, 28)
        h, w = m.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        c, s = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * s + w * c), int(h * c + w * s)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        m = cv2.warpAffine(m, M, (nw, nh))
    return m, [(0, m.shape[1], latex(nodes))]


def chalk(mask, rng, kind):
    """chalk is grainy with broken strokes; markers are smooth"""
    m = mask.astype(np.float32) / 255
    if kind != "white":
        grain = rng.random(m.shape).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), rng.uniform(0.5, 1.2))
        m = m * np.clip((grain - rng.uniform(0.15, 0.4)) * 2.5, 0, 1)
        m = np.maximum(m, cv2.GaussianBlur(m, (0, 0), 1.0) * 0.6)
    return m


def background(rng):
    """an empty board as the camera will see it before writing: colour, uneven paint, marker / chalk colours, and
    faint smeared traces of earlier, erased writing (never part of the answer)"""
    kind = rng.choice(["black", "green", "white"], p=[0.35, 0.35, 0.3])
    W, H = int(rng.integers(1400, 2200)), 0
    H = int(W * rng.uniform(0.45, 0.65))
    if kind == "black":
        bg = np.array([rng.uniform(20, 45)] * 3) + rng.uniform(-5, 5, 3)
    elif kind == "green":
        bg = np.array([rng.uniform(35, 60), rng.uniform(60, 90), rng.uniform(40, 60)])  # BGR
    else:
        bg = np.array([rng.uniform(215, 245)] * 3) + rng.uniform(-6, 6, 3)
    img = np.ones((H, W, 3), np.float32) * bg
    low = cv2.resize(rng.normal(0, 1, (8, 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    img += low[..., None] * rng.uniform(3, 10)
    if kind == "white":
        inks = [(150, 60, 20), (30, 30, 30), (40, 40, 190), (40, 130, 40)]   # blue, black, red, green markers
    else:
        inks = [(235, 235, 235)] * 4 + [(120, 225, 240), (200, 160, 240), (230, 200, 140)]  # white, yellow, pink, blue
    # faint traces of earlier, erased writing (not part of the answer)
    for _ in range(int(rng.integers(0, 6))):
        t = board_line(rng, rng.choice(["hi", "mr", "en"]))
        m, _ = render_text_line(t, rng, int(rng.integers(40, 80)))
        if m is None:
            continue
        # wiped with a duster: smeared sideways and blurred until it cannot be read (it is not in the answer)
        k = int(rng.integers(25, 60))
        m = cv2.filter2D(m.astype(np.float32), -1, np.ones((3, k), np.float32) / (3 * k))
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(5, 9)) / 255 * rng.uniform(0.08, 0.2)
        y, x = int(rng.integers(0, max(1, H - m.shape[0]))), int(rng.integers(0, max(1, W - m.shape[1])))
        m = m[:H - y, :W - x]
        col = np.array(inks[0], np.float32)
        img[y:y + m.shape[0], x:x + m.shape[1]] += (col - img[y:y + m.shape[0], x:x + m.shape[1]]) * m[..., None]
    return kind, W, H, img, inks


def make(i):
    rng = np.random.default_rng(i + SEED_OFFSET + (10**9 if S["test"] else 0) + (2 * 10**9 if MATH_P else 0) +
                                (4 * 10**9 if CONTENT_P else 0))
    kind, W, H, img, inks = background(rng)
    lang = rng.choice(["hi", "mr", "en", "mix"], p=[0.3, 0.3, 0.25, 0.15])
    # the camera's final scale is drawn first, so writing is never too small to read in the final image
    # (text that cannot be read but is in the answer would teach guessing); >= 24 px font, as in real classes
    cam = rng.uniform(0.45, 0.85)
    size = max(int(rng.integers(44, 90)), int(24 / (cam * 1280 / W)))
    y = int(rng.integers(20, 80))
    left = int(rng.integers(30, 200))
    placed = []  # (line_index, word, box in board pixels)
    line_ink = {}  # line_index -> (x, y, glyph mask): which pixels of each word are actually chalk
    nlines, target, tries = 0, int(rng.integers(2, 10)), 0
    main_ink = inks[int(rng.integers(len(inks)))]
    while nlines < target and tries < 30:
        tries += 1
        ll = lang if lang != "mix" else rng.choice(["hi", "mr", "en"])
        s = int(size * (1.25 if nlines == 0 and rng.random() < 0.5 else rng.uniform(0.85, 1.1)))
        r = rng.random()
        if r < CONTENT_P + MATH_P:
            m, words = render_formula_line(rng, s) if r < CONTENT_P else render_math_line(rng, s)
            if m is None or m.shape[1] > W - left - 20 or y + m.shape[0] > H - 20:
                continue  # a formula is never cut: half an equation is a different equation
        else:
            m, words = render_text_line(board_line(rng, ll), rng, s)
        if m is None:
            continue
        if m.shape[1] > W - left - 20:  # too long for the board: keep the words that fit
            cut = [w for w in words if w[1] <= W - left - 20]
            if not cut:
                break
            m, words = m[:, :cut[-1][1] + 2], cut
        if y + m.shape[0] > H - 20:
            break
        x = left + int(rng.integers(-20, 40))
        a = chalk(m, rng, kind)
        ink = np.array(main_ink if rng.random() < 0.75 else inks[int(rng.integers(len(inks)))], np.float32)
        ink = ink + rng.uniform(-15, 15, 3)
        reg = img[y:y + a.shape[0], x:x + a.shape[1]]
        a = a[:reg.shape[0], :reg.shape[1]]
        reg += (ink - reg) * (a[..., None] * rng.uniform(0.7, 1.0))
        rows = np.where(m.max(1) > 0)[0]
        line_ink[nlines] = (x, y, m[:reg.shape[0], :reg.shape[1]] > 64)
        for x0, x1, w in words:
            placed.append((nlines, w, (x + x0, y + rows[0], x + x1, y + rows[-1])))
        if rng.random() < 0.12:  # underline the line
            yy = y + rows[-1] + 6
            cv2.line(img, (x, yy), (x + int(m.shape[1] * rng.uniform(0.5, 1)), yy + int(rng.integers(-6, 6))),
                     tuple(float(c) for c in ink), int(rng.integers(2, 5)))
        y += int(m.shape[0] * rng.uniform(0.95, 1.5))
        nlines += 1
    if not placed:
        return None
    return finish(img, rng, kind, inks, placed, line_ink, W, H, lang, cam)


def finish(img, rng, kind, inks, placed, line_ink, W, H, lang, cam, allow_empty=False):
    """everything after the writing: shapes, a person in front, light, camera; -> parquet row.
    placed = [(line_index, word, box)], line_index order = answer order. allow_empty: a board with nothing (left)
    to read is a valid example whose answer is "" (without it a model invents text on a near-empty board)."""
    # shapes / arrows that are not text (the model must not turn them into letters)
    for _ in range(int(rng.integers(0, 3))):
        c = tuple(float(v) for v in inks[int(rng.integers(len(inks)))])
        cx, cy = int(rng.integers(W // 2, W - 60)), int(rng.integers(60, H - 60))
        r = int(rng.integers(30, 120))
        k = rng.integers(3)
        if k == 0:
            cv2.circle(img, (cx, cy), r, c, int(rng.integers(2, 5)))
        elif k == 1:
            cv2.rectangle(img, (cx - r, cy - r // 2), (cx + r, cy + r // 2), c, int(rng.integers(2, 5)))
        else:
            cv2.arrowedLine(img, (cx - r, cy), (cx + r, cy + int(rng.integers(-r, r))), c, int(rng.integers(2, 5)))
    # a person in front of the board: a word leaves the answer as soon as a visible part of its own chalk is covered
    # (> 2% of its ink pixels; a box-area rule let a head cover "+3m" inside a long formula that stayed in the answer).
    # A formula line is one unit, so any covered part removes the whole formula: half an equation is another equation.
    hidden = set()
    if rng.random() < 0.3:
        pw, px = int(W * rng.uniform(0.12, 0.25)), int(rng.integers(0, W))
        top = int(H * rng.uniform(0.15, 0.6))
        person = np.zeros((H, W), np.uint8)
        cv2.ellipse(person, (px, top + pw // 3), (pw // 4, pw // 3), 0, 0, 360, 255, -1)          # head
        cv2.rectangle(person, (px - pw // 2, top + int(pw * 0.6)), (px + pw // 2, H), 255, -1)   # body
        person = cv2.GaussianBlur(person, (0, 0), 3).astype(np.float32) / 255
        cloth = rng.uniform(20, 200, 3)
        img = img * (1 - person[..., None]) + cloth * person[..., None]
        for j, (li, _, (x0, y0, x1, y1)) in enumerate(placed):
            lx, ly, ink_m = line_ink[li]
            ink_w = ink_m[:, max(0, x0 - lx):max(0, x1 - lx)]
            cov = person[ly:ly + ink_w.shape[0], x0:x0 + ink_w.shape[1]] > 0.5
            ink_w = ink_w[:cov.shape[0], :cov.shape[1]]
            if ink_w.sum() and (cov & ink_w).sum() / ink_w.sum() > 0.02:
                hidden.add(j)
    lines = {}
    for j, (li, w, _) in enumerate(placed):
        if j not in hidden:
            lines.setdefault(li, []).append(w)
    text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
    if not text.strip() and not allow_empty:
        return None
    # light: uneven brightness and glare
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1 + rng.uniform(-0.25, 0.15) * (xx / W - 0.5) + rng.uniform(-0.2, 0.1) * (yy / H - 0.5)
    img = img * grad[..., None]
    if rng.random() < 0.4:
        gx, gy = rng.uniform(0, W), rng.uniform(0, H * 0.6)
        g = np.exp(-(((xx - gx) / (W * rng.uniform(0.1, 0.3))) ** 2 + ((yy - gy) / (H * rng.uniform(0.1, 0.3))) ** 2))
        img += g[..., None] * rng.uniform(30, 110)
    img = np.clip(img, 0, 255).astype(np.uint8)
    # camera: angle, distance, focus, compression
    d = W * rng.uniform(0, 0.12)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = src + np.float32(rng.uniform(-d, d, (4, 2)))
    dst -= dst.min(0)
    Mp = cv2.getPerspectiveTransform(src, dst)
    ow, oh = int(dst[:, 0].max()), int(dst[:, 1].max())
    img = cv2.warpPerspective(img, Mp, (ow, oh), borderMode=cv2.BORDER_REPLICATE)
    scale = cam * 1280 / max(ow, oh)   # small text from the back of the room (drawn above, before the text)
    img = cv2.resize(img, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.3))
    if rng.random() < 0.15:  # motion blur
        k = int(rng.integers(3, 7))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2] = 1 / k
        img = cv2.filter2D(img, -1, ker)
    img = np.clip(img + rng.normal(0, rng.uniform(1, 6), img.shape), 0, 255).astype(np.uint8)
    up = 1280 / max(img.shape[:2])  # what the camera pipeline hands over: frames up to 1280 px
    if up > 1:
        img = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 90))])
    # where each fully visible line ended up in the final image (same camera warp / scale as the pixels; no random
    # draws here, so the images and answers stay identical to earlier runs). For line-level OCR training and tests.
    k = scale * max(up, 1)
    out_lines = []
    for li, ws in sorted(lines.items()):
        js = [j for j, (l2, _, _) in enumerate(placed) if l2 == li]
        if any(j in hidden for j in js):
            continue  # a partly covered line: its picture and its text would not match
        bx = np.array([placed[j][2] for j in js], np.float32)
        x0, y0, x1, y1 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
        q = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), Mp)[0] * k
        out_lines.append({"text": " ".join(ws), "quad": [[round(float(a), 1), round(float(b), 1)] for a, b in q]})
    return {"jpg": jpg.tobytes(), "text": text, "lang": str(lang), "lines": json.dumps(out_lines, ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--test", action="store_true", help="held-out fonts and corpus lines")
    ap.add_argument("--math", type=float, default=0.0, help="share of template math lines (answers in LaTeX)")
    ap.add_argument("--content", type=float, default=0.0, help="share of real formula lines (data/content)")
    ap.add_argument("--extra_fonts", action="store_true", help="training only: + fonts/board_extra")
    ap.add_argument("--seed_offset", type=int, default=0)
    a = ap.parse_args()
    global MATH_P, CONTENT_P, EXTRA_FONTS, SEED_OFFSET
    MATH_P, CONTENT_P = a.math, a.content
    if a.extra_fonts and a.test:
        raise SystemExit("--extra_fonts is for training data only (the test must use unseen fonts)")
    EXTRA_FONTS, SEED_OFFSET = a.extra_fonts, a.seed_offset
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, part = [], 0
    with Pool(a.workers, initializer=_init, initargs=(1 if a.test else 0, a.test)) as pool:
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
