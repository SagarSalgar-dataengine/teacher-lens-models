"""One meaning, two spellings. Board maths is answered in LaTeX by the VLM (x^{2}, \\frac{3}{a}, \\times, \\ce{H2SO4}).
Our OCR's line reader emits one character per written symbol, so it uses a compact spelling of the same thing:
  \\times -> x-sign, \\rightarrow -> arrow, Greek commands -> Greek letters, \\frac{a}{b} -> {a}<fraction slash>{b},
  \\sqrt{x} -> root-sign{x}, \\ce{H2SO4} -> H2SO4 (chemistry written as on the board), \\text{..} / \\mathrm{..} -> ..
to_compact() makes OCR labels; compare_form() maps EITHER spelling to one form, so agreement between the two readers
(and scores against the answer) measure reading, not spelling. Pure string rules, the same both ways.
"""
import re

SYMBOLS = {
    "times": "×", "div": "÷", "pm": "±", "cdot": "·", "rightarrow": "→", "to": "→", "leftarrow": "←",
    "leftrightarrow": "↔", "rightleftharpoons": "⇌", "uparrow": "↑", "downarrow": "↓", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "neq": "≠", "approx": "≈", "propto": "∝", "infty": "∞", "degree": "°", "circ": "°",
    "angle": "∠", "triangle": "△", "Delta": "Δ", "alpha": "α", "beta": "β", "gamma": "γ", "theta": "θ",
    "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "omega": "ω", "Omega": "Ω", "phi": "φ",
}
FRAC, ROOT = "⁄", "√"
# characters the OCR alphabet needs on top of letters / digits / ASCII punctuation (appended to ocr.charset)
OCR_EXTRA = sorted(set(SYMBOLS.values()) | {FRAC, ROOT})

_CMD = re.compile(r"\\([A-Za-z]+) ?")


def _group(s, i):
    """s[i] == '{': return (inside, index after the matching '}')"""
    depth = 0
    for j in range(i, len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError(f"unbalanced braces: {s!r}")


def to_compact(tex):
    out, i = [], 0
    while i < len(tex):
        if tex.startswith("\\frac", i) and tex[i + 5:i + 6] == "{":
            a, j = _group(tex, i + 5)
            b, k = _group(tex, j)
            out.append("{" + to_compact(a) + "}" + FRAC + "{" + to_compact(b) + "}")
            i = k
        elif tex.startswith("\\sqrt", i) and tex[i + 5:i + 6] == "{":
            a, j = _group(tex, i + 5)
            out.append(ROOT + "{" + to_compact(a) + "}")
            i = j
        elif re.match(r"\\(ce|text|mathrm)\{", tex[i:]):
            a, j = _group(tex, tex.index("{", i))
            if tex.startswith("\\ce", i):  # mhchem arrows as drawn
                a = a.replace("<=>", "⇌").replace("->", "→").replace("<-", "←")
            out.append(to_compact(a))
            i = j
        elif tex[i] == "\\":
            m = _CMD.match(tex, i)
            if m and m.group(1) in ("left", "right"):  # sizing only: the bracket that follows is kept
                i = m.end()
            elif m and m.group(1) in SYMBOLS:
                out.append(SYMBOLS[m.group(1)])
                i = m.end()
            elif tex[i + 1:i + 2] in ",;! ":  # LaTeX spacing
                out.append(" ")
                i += 2
            else:
                out.append(tex[i])
                i += 1
        else:
            out.append(tex[i])
            i += 1
    return " ".join("".join(out).split())


def compare_form(t):
    """either spelling -> one form: compact, math delimiters gone, no spaces around operators"""
    t = re.sub(r"\$+|\\[()\[\]]", "", t)
    try:
        t = to_compact(t)
    except ValueError:
        pass
    t = re.sub(r"\^\{(\w)\}", r"^\1", t)   # x^{2} == x^2
    t = re.sub(r"_\{(\w)\}", r"_\1", t)
    t = re.sub(r"\s*([=+\-×÷±→←↔↑↓⇌<>≤≥≠≈∝·/⁄^_()])\s*", r"\1", t)
    return " ".join(t.split())


if __name__ == "__main__":
    for s in [r"b^{2}-4ac=(-8)^{2}-4\times 4\times (-23)", r"\frac{3}{a}+a=2", r"\ce{CaCO3 + 2HCl -> CaCl2}",
              r"E=\frac{1}{2}mv^{2}", r"\sqrt{x^{2}+1}\geq 1", r"\Delta x \propto \frac{\lambda}{\pi}",
              r"F=\left(ma\right)", r"a\rightarrow b"]:
        print(f"{s:45s} -> {to_compact(s):30s} | {compare_form(s)}")
