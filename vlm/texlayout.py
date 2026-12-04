"""Any school-level formula -> a layout tree -> handwriting, and the one answer format for formulas.

  tree = parse_tex(r"E_{k}=\\frac{1}{2}mv^2")      math (LaTeX subset)
  tree = parse_chem("CaCO3 + 2 HCl -> CaCl2 + CO2")   chemistry (mhchem-like)
  answer = latex(tree)    canonical: x^{2}, \\frac{a}{b}, \\ce{...}; the same writing always gives the same answer
  img, base = draw(tree, font_path, size)              white-on-black mask

Tree nodes: ("t", text) | ("sup", tree) | ("sub", tree) | ("frac", tree, tree) | ("sqrt", tree) | ("arrow", "->"|"<=>")
Anything outside the subset raises Unsupported: such a formula is skipped, never drawn half right.
"""
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SYM = {"times": "×", "div": "÷", "pm": "±", "cdot": "·", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠",
       "approx": "≈", "propto": "∝", "infty": "∞", "circ": "°", "degree": "°", "angle": "∠", "triangle": "△",
       "Delta": "Δ", "alpha": "α", "beta": "β", "gamma": "γ", "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π",
       "rho": "ρ", "sigma": "σ", "omega": "ω", "Omega": "Ω", "phi": "φ", "uparrow": "↑", "downarrow": "↓"}
ARROWS = {"rightarrow": "->", "to": "->", "leftarrow": "<-", "leftrightarrow": "<->", "rightleftharpoons": "<=>"}
BACK = {v: k for k, v in SYM.items() if k not in ("leq", "geq", "degree")}
SPACE = {",", ";", " ", "!", "quad", "qquad"}


class Unsupported(ValueError):
    pass


def tokens(s):
    return re.findall(r"\\[A-Za-z]+|\\.|[{}^_]|[^\\{}^_]", s)


def parse_tex(s):
    toks = tokens(s)
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(toks):
            raise Unsupported("dangling ^ or _")
        t = toks[pos]
        pos += 1
        if t == "{":
            g = group()
            return g
        if t.startswith("\\"):
            return command(t)
        return [("t", t)]

    def command(t):
        nonlocal pos
        name = t[1:]
        if name == "frac":
            return [("frac", atom(), atom())]
        if name == "sqrt":
            if pos < len(toks) and toks[pos] == "[":
                raise Unsupported("root with index")
            return [("sqrt", atom())]
        if name in ("text", "mathrm", "textrm", "mathit"):
            g = atom()
            return [("t", "".join(x[1] for x in g if x[0] == "t"))] if all(x[0] == "t" for x in g) else g
        if name in ("left", "right"):
            return []
        if name in SYM:
            return [("t", SYM[name])]
        if name in ARROWS:
            return [("arrow", ARROWS[name])]
        if name in SPACE:
            return [("t", " ")]
        if name == "%":
            return [("t", "%")]
        raise Unsupported(t)

    def group():
        nonlocal pos
        out = []
        while pos < len(toks):
            t = toks[pos]
            if t == "}":
                pos += 1
                return out
            pos += 1
            if t in ("^", "_"):
                out.append(("sup" if t == "^" else "sub", atom()))
            elif t == "{":
                out += group()
            elif t.startswith("\\"):
                out += command(t)
            else:
                out.append(("t", t))
        return out

    tree = group()
    if pos < len(toks):
        raise Unsupported("unbalanced braces")
    return merge(tree)


def merge(tree):
    """join neighbouring text pieces; normalise spaces"""
    out = []
    for n in tree:
        if n[0] == "t" and out and out[-1][0] == "t":
            out[-1] = ("t", out[-1][1] + n[1])
        elif n[0] in ("sup", "sub", "sqrt"):
            out.append((n[0], merge(n[1])))
        elif n[0] == "frac":
            out.append(("frac", merge(n[1]), merge(n[2])))
        else:
            out.append(n)
    return [("t", re.sub(r"\s+", " ", n[1])) if n[0] == "t" else n for n in out if not (n[0] == "t" and n[1] == "")]


def parse_chem(s):
    """mhchem-like: 2 H2O, Fe^{2+}, SO4^2-, Ag+, e-, ->, <=>, ↑"""
    s = s.replace("→", "->").replace("⇌", "<=>").replace("−", "-").replace("⟶", "->")
    out = []
    for part in re.split(r"(\s*(?:<=>|<->|->|<-)\s*|\s+\+\s+)", s.strip()):
        if not part or not part.strip():
            continue
        p = part.strip()
        if p in ("->", "<=>", "<->", "<-"):
            out.append(("arrow", p))
            continue
        if p == "+":
            out.append(("t", " + "))
            continue
        m = re.fullmatch(r"(\d*)\s*([A-Za-z0-9()\[\]·.]+?)(?:\^\{?([0-9]*[+-])\}?|([+-]))?\s*(↑|↓)?", p)
        if not m:
            raise Unsupported(p)
        coef, body, charge, charge2, gas = m.groups()
        if coef:
            out.append(("t", coef))
        for piece in re.findall(r"[A-Z][a-z]?|[a-z]|\d+|[()\[\]·.]", body):
            if piece.isdigit() and out and (out[-1][0] == "t" and re.search(r"[A-Za-z)\]]$", out[-1][1])
                                            or out[-1][0] == "sub"):
                if out[-1][0] == "sub":
                    raise Unsupported("double subscript")
                out.append(("sub", [("t", piece)]))
            else:
                out.append(("t", piece))
        ch = charge or charge2
        if ch:
            out.append(("sup", [("t", ch)]))
        if gas:
            out.append(("t", gas))
    if not out:
        raise Unsupported("empty")
    return [("ce", merge(out))]


def latex(tree):
    o = []
    for n in tree:
        k = n[0]
        if k == "t":
            o.append("".join("\\" + BACK[c] + " " if c in BACK else c for c in n[1]))
        elif k in ("sup", "sub"):
            o.append(("^{" if k == "sup" else "_{") + latex(n[1]) + "}")
        elif k == "frac":
            o.append("\\frac{" + latex(n[1]) + "}{" + latex(n[2]) + "}")
        elif k == "sqrt":
            o.append("\\sqrt{" + latex(n[1]) + "}")
        elif k == "arrow":
            o.append({"->": "\\rightarrow ", "<-": "\\leftarrow ", "<->": "\\leftrightarrow ",
                      "<=>": "\\rightleftharpoons "}[n[1]])
        elif k == "ce":
            o.append("\\ce{" + chem_text(n[1]) + "}")
    return re.sub(r" +", " ", "".join(o)).strip()


def chem_text(tree):
    o = []
    for n in tree:
        if n[0] == "t":
            o.append(n[1])
        elif n[0] == "sub":
            o.append(latex(n[1]))
        elif n[0] == "sup":
            o.append("^{" + latex(n[1]) + "}")
        elif n[0] == "arrow":
            o.append(" " + n[1] + " ")
    return re.sub(r" +", " ", "".join(o)).strip()


# ----------------------------------------------------------------------------------------------- drawing
_FONTS, _CMAP = {}, {}


def _font(path, size):
    k = (path, size)
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(path, size)
    return _FONTS[k]


def covered(path, text):
    if path not in _CMAP:
        from fontTools.ttLib import TTFont
        _CMAP[path] = set(TTFont(path).getBestCmap())
    return all(ord(c) in _CMAP[path] for c in text if not c.isspace())


FALLBACK = str(__import__("pathlib").Path.home() / "indic-doc-ocr/fonts/NotoSans_wdth_wght.ttf")


def _text(s, path, size):
    if not covered(path, s):
        # handwriting fonts rarely have Greek letters: those characters come from a plain font, the rest stays
        runs, cur, cur_p = [], "", None
        for c in s:
            p = path if (c.isspace() or covered(path, c)) else FALLBACK
            if p == FALLBACK and not covered(FALLBACK, c):
                raise Unsupported("glyph missing: " + c)
            if p != cur_p and cur:
                runs.append((cur, cur_p))
                cur = ""
            cur, cur_p = cur + c, p
        runs.append((cur, cur_p))
        return _hcat([_text(r, p, size) for r, p in runs])
    f = _font(path, size)
    asc, desc = f.getmetrics()
    im = Image.new("L", (int(f.getlength(s)) + 12, asc + desc + 12), 0)
    ImageDraw.Draw(im).text((6, 6), s, font=f, fill=255)
    return np.array(im), 6 + asc


def _arrow(kind, size):
    w, h = int(size * 1.6), int(size * 0.9)
    m = np.zeros((h, w), np.uint8)
    t = max(2, size // 20)
    y = h // 2
    if kind == "<=>":
        cv2.line(m, (4, y - t * 2), (w - 6, y - t * 2), 255, t)
        cv2.line(m, (w - 6, y - t * 2), (w - 6 - size // 4, y - t * 2 - size // 6), 255, t)
        cv2.line(m, (4, y + t * 2), (w - 6, y + t * 2), 255, t)
        cv2.line(m, (4, y + t * 2), (4 + size // 4, y + t * 2 + size // 6), 255, t)
    else:
        cv2.line(m, (4, y), (w - 6, y), 255, t)
        if kind in ("->", "<->"):
            cv2.line(m, (w - 6, y), (w - 6 - size // 4, y - size // 6), 255, t)
            cv2.line(m, (w - 6, y), (w - 6 - size // 4, y + size // 6), 255, t)
        if kind in ("<-", "<->"):
            cv2.line(m, (4, y), (4 + size // 4, y - size // 6), 255, t)
            cv2.line(m, (4, y), (4 + size // 4, y + size // 6), 255, t)
    return m, y + int(size * 0.3)


def _hcat(parts):
    top = max(b for _, b in parts)
    bot = max(m.shape[0] - b for m, b in parts)
    out = np.zeros((top + bot, sum(m.shape[1] for m, _ in parts)), np.uint8)
    x = 0
    for m, b in parts:
        sl = out[top - b:top - b + m.shape[0], x:x + m.shape[1]]
        np.maximum(sl, m, out=sl)
        x += m.shape[1]
    return out, top


def draw(tree, path, size):
    parts = []
    for n in tree:
        k = n[0]
        if k == "t":
            parts.append(_text(n[1], path, size))
        elif k == "ce":
            parts.append(draw(n[1], path, size))
        elif k in ("sup", "sub"):
            m, b = draw(n[1], path, max(10, int(size * 0.6)))
            parts.append((m, b + int(size * 0.45)) if k == "sup" else (m, max(1, b - int(size * 0.28))))
        elif k == "frac":
            a, _ = draw(n[1], path, int(size * 0.85))
            c, _ = draw(n[2], path, int(size * 0.85))
            w = max(a.shape[1], c.shape[1]) + 16
            m = np.zeros((a.shape[0] + c.shape[0] + 10, w), np.uint8)
            m[:a.shape[0], (w - a.shape[1]) // 2:(w - a.shape[1]) // 2 + a.shape[1]] = a
            ly = a.shape[0] + 4
            cv2.line(m, (2, ly), (w - 3, ly), 255, max(2, size // 22))
            m[ly + 6:ly + 6 + c.shape[0], (w - c.shape[1]) // 2:(w - c.shape[1]) // 2 + c.shape[1]] = c
            parts.append((m, ly + int(size * 0.3)))
        elif k == "sqrt":
            inner, ib = draw(n[1], path, size)
            h, w = inner.shape
            rw = int(size * 0.6)
            m = np.zeros((h + 8, w + rw + 6), np.uint8)
            m[8:, rw:rw + w] = inner
            pts = [(0, int(h * 0.65)), (rw // 3, int(h * 0.55)), (int(rw * 0.6), h + 4), (rw - 2, 4), (w + rw + 4, 4)]
            for p, q in zip(pts, pts[1:]):
                cv2.line(m, p, q, 255, max(2, size // 22))
            parts.append((m, ib + 8))
        elif k == "arrow":
            parts.append(_arrow(n[1], size))
    if not parts:
        raise Unsupported("nothing to draw")
    m, b = _hcat(parts)
    cols = np.where(m.max(0) > 0)[0]
    if not len(cols):
        raise Unsupported("no ink")
    return m[:, cols[0]:cols[-1] + 1], b
