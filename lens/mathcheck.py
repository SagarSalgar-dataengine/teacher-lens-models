"""Maths check of a board reading, without an answer key.

A worked solution on a board is a chain: x^2-x-6=0, x^2-3x+2x-6=0, (x-3)(x+2)=0, x-3=0, x=3 ... Every step has
the same (or a subset of the) solutions of the step it came from. A misread digit (x-8 for x-9, 6 for b, 2/3 for 3)
breaks the chain. So each equation in one unknown is checked against the other equations on the same board:

  consistent    its solutions are a subset / superset of another equation's solutions, or it is the same
                polynomial up to a factor (a rewritten step)
  inconsistent  it parses, at least one other equation parses, and none of them is consistent with it
  alone         it is the only equation in that unknown (nothing to check against)

Uses sympy; nothing about the lesson is hard-coded (any letter can be the unknown, any operations).

  python lens/mathcheck.py READING.json             -> per board + totals (reading = vlm_<tag>.json)
  from lens.mathcheck import check_board; check_board(text) -> list of line results
"""
import json
import re
import sys

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

TR = standard_transformations + (implicit_multiplication_application, convert_xor)
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
SPLIT = re.compile(r"\\Rightarrow|\\implies|\\Leftrightarrow|=>|⇒|;|,|\\quad|\\qquad|\s{3,}")


def brace(s, i):
    """index after the {...} group starting at s[i] == '{'"""
    d = 0
    for k in range(i, len(s)):
        d += s[k] == "{"
        d -= s[k] == "}"
        if d == 0:
            return k + 1
    return len(s)


def latex_to_plain(t):
    t = t.translate(DEV).replace("$", "")
    for a, b in ((r"\left", ""), (r"\right", ""), (r"\times", "*"), (r"\cdot", "*"), (r"\div", "/"), ("×", "*"),
                 ("÷", "/"), ("−", "-"), (r"\,", ""), (r"\!", ""), (r"\ ", "")):
        t = t.replace(a, b)
    while r"\frac" in t:  # \frac{a}{b} -> ((a)/(b)), nested ones from the inside out
        i = t.rfind(r"\frac")
        j = i + 5
        if j >= len(t) or t[j] != "{":
            t = t[:i] + t[j:]
            continue
        k = brace(t, j)
        if k >= len(t) or t[k] != "{":
            return None
        m = brace(t, k)
        t = t[:i] + f"(({t[j + 1:k - 1]})/({t[k + 1:m - 1]}))" + t[m:]
    while r"\sqrt" in t:
        i = t.find(r"\sqrt")
        j = i + 5
        if j < len(t) and t[j] == "{":
            k = brace(t, j)
            t = t[:i] + f"sqrt({t[j + 1:k - 1]})" + t[k:]
        else:
            t = t[:i] + "sqrt" + t[j:]
    t = t.replace("{", "(").replace("}", ")")
    if "\\" in t or re.search(r"[^\x00-\x7f]", t):
        return None  # other commands / words: not a plain equation
    return t


NUMBERED = re.compile(r"^\s*\(?[0-9०-९]{1,2}\s*[.)]\s+")  # "1) ", "२. ", "(3) " in front of a problem


def parse_eq(piece):
    """'x^{2}-x-6=0' -> sympy expression lhs-rhs (None if not one equation in one unknown)"""
    p = latex_to_plain(NUMBERED.sub("", piece))
    if p is None or p.count("=") != 1:
        return None
    lhs, rhs = (s.strip() for s in p.split("="))
    if not lhs or not rhs or re.search(r"[a-zA-Z]{2,}", re.sub(r"sqrt", "", lhs + " " + rhs)):
        return None
    try:
        e = sp.expand(parse_expr(lhs, transformations=TR) - parse_expr(rhs, transformations=TR))
    except Exception:
        return None
    fs = e.free_symbols
    if len(fs) != 1 or e == 0:
        return None
    return e


def roots(e):
    x = next(iter(e.free_symbols))
    try:
        num, den = sp.fraction(sp.together(e))
        p = sp.Poly(num, x)
        if p.degree() < 1 or p.degree() > 4:
            return None
        r = set()
        for v in sp.roots(p, multiple=True):
            if den.subs(x, v) != 0:
                r.add(sp.nsimplify(sp.N(v, 12), rational=False) if not v.is_Rational else v)
        return frozenset(sp.N(v, 8) for v in r)
    except Exception:
        return None


def related(a, b):
    """two steps of one solution: same polynomial up to a factor, or one's solutions contain the other's"""
    ea, ra = a
    eb, rb = b
    if ea.free_symbols != eb.free_symbols:
        return False
    try:
        q = sp.simplify(ea / eb)
        if q.is_number and q != 0:
            return True
    except Exception:
        pass
    if ra is None or rb is None or not ra or not rb:
        return False
    close = lambda u, v: abs(complex(u) - complex(v)) < 1e-6
    sub = lambda s, t: all(any(close(u, v) for v in t) for u in s)
    return sub(ra, rb) or sub(rb, ra)


def check_board(text):
    eqs = []
    for li, line in enumerate(str(text).splitlines()):
        for piece in SPLIT.split(line):
            e = parse_eq(piece)
            if e is not None:
                eqs.append({"line": li, "eq": piece.strip(), "e": e, "r": roots(e)})
    out = []
    for i, q in enumerate(eqs):
        others = [o for j, o in enumerate(eqs) if j != i and o["e"].free_symbols == q["e"].free_symbols]
        if not others:
            status = "alone"
        else:
            status = "consistent" if any(related((q["e"], q["r"]), (o["e"], o["r"])) for o in others) else "inconsistent"
        out.append({"line": q["line"], "eq": q["eq"], "status": status})
    return out


def main():
    rows = json.load(open(sys.argv[1], encoding="utf-8"))
    tot = {"consistent": 0, "inconsistent": 0, "alone": 0}
    for r in rows:
        res = check_board(r["text"])
        for x in res:
            tot[x["status"]] += 1
        bad = [x["eq"] for x in res if x["status"] == "inconsistent"]
        print(f"{r['file']}: {sum(x['status'] == 'consistent' for x in res)} ok, {len(bad)} broken {bad if bad else ''}")
    n = tot["consistent"] + tot["inconsistent"]
    print(json.dumps({**tot, "consistent % of checkable": round(100 * tot["consistent"] / max(1, n), 1)}))


if __name__ == "__main__":
    main()
