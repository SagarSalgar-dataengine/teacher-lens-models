"""Real formulas from Wikipedia (CC BY-SA) in English, Hindi and Marathi: math / physics (<math>) and chemistry
(<chem>, \\ce{...}, {{chem2|...}}), so board training content comes from real writing, not hand-made templates.

  python -m vlm.content --out data/content --max_pages 4000
-> data/content/formulas.jsonl {"lang", "kind": "math"|"chem", "latex", "page"}

Polite use of the public MediaWiki API: one request at a time, a generic client name, maxlag.
School level is kept with a complexity filter (length, nesting, allowed commands), not a topic list.
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "teacher-lens-research/0.1 (offline dataset build)"}
# LaTeX commands a school board can show and our renderer draws; anything else -> formula skipped
ALLOWED = {"frac", "sqrt", "times", "div", "pm", "cdot", "rightarrow", "to", "leftarrow", "leftrightarrow",
           "rightleftharpoons", "Delta", "alpha", "beta", "gamma", "theta", "lambda", "mu", "pi", "rho", "sigma",
           "omega", "Omega", "phi", "degree", "circ", "le", "ge", "leq", "geq", "neq", "approx", "propto", "infty",
           "text", "mathrm", "left", "right", "quad", "ce", "uparrow", "downarrow", "angle", "triangle", "%", ",",
           ";", " "}


def api(lang, **p):
    for _ in range(5):
        r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", params={**p, "format": "json", "maxlag": 5},
                         headers=UA, timeout=60)
        if r.status_code == 200 and "error" not in r.json():
            return r.json()
        time.sleep(10)
    return {}


def search(lang, query, limit):
    titles, off = [], 0
    while len(titles) < limit:
        j = api(lang, action="query", list="search", srsearch=query, srlimit=500, sroffset=off, srnamespace=0)
        hits = j.get("query", {}).get("search", [])
        titles += [h["title"] for h in hits]
        if not hits or "continue" not in j:
            break
        off = j["continue"]["sroffset"]
        time.sleep(1)
    return titles[:limit]


def wikitext(lang, titles):
    j = api(lang, action="query", prop="revisions", rvprop="content", rvslots="main", titles="|".join(titles))
    for p in j.get("query", {}).get("pages", {}).values():
        rev = p.get("revisions")
        if rev:
            yield p["title"], rev[0]["slots"]["main"]["*"]


def school_level(tex, kind="math"):
    t = re.sub(r"(\\[,;! ]|\\$|\\quad)+", " ", tex).strip().strip(",.;").strip()
    if kind == "math" and not re.search(r"[=<>]|\\(le|ge|leq|geq|neq|approx|propto|rightarrow|to)\b", t):
        return None  # a lone symbol or term is not a board line; an equation or relation is
    if kind == "chem":
        if "=" in t or not re.search(r"[A-Z]", t):
            return None  # template parameters (link=...) or no element symbol
        t = re.sub(r"\((\d*[+-])\)", r"^{\1}", t)  # chem2 charges Fe(2+) -> Fe^{2+}
    if not (2 <= len(t) <= 60) or "\\\\" in t or "&" in t or "\\begin" in t:
        return None
    cmds = set(re.findall(r"\\([A-Za-z]+|.)", t))
    if not cmds <= ALLOWED:
        return None
    depth, mx = 0, 0
    for c in t:
        depth += c == "{"
        depth -= c == "}"
        mx = max(mx, depth)
        if depth < 0:
            return None
    if depth or mx > 3 or t.count("\\frac") > 2:
        return None
    return t


def extract(text):
    out = []
    for m in re.finditer(r"<math[^>]*>(.*?)</math>", text, re.S):
        body = m.group(1)
        for ce in re.findall(r"\\ce\{((?:[^{}]|\{[^{}]*\})*)\}", body):
            out.append(("chem", ce))
        if "\\ce" not in body:
            out.append(("math", body))
    out += [("chem", x) for x in re.findall(r"<chem>(.*?)</chem>", text, re.S)]
    out += [("chem", x) for x in re.findall(r"<ce>(.*?)</ce>", text, re.S)]
    out += [("chem", x.split("|")[0]) for x in re.findall(r"\{\{chem2\|([^{}]*)\}\}", text)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/content")
    ap.add_argument("--max_pages", type=int, default=4000)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    seen, n = set(), 0
    with open(out / "formulas.jsonl", "w", encoding="utf-8") as fo:
        for lang, cap in (("hi", a.max_pages), ("mr", a.max_pages), ("en", a.max_pages)):
            titles = sorted(set(search(lang, 'insource:"<math"', cap) + search(lang, 'insource:"<chem"', cap // 2) +
                                search(lang, 'insource:"chem2"', cap // 2)))
            print(lang, len(titles), "pages", flush=True)
            for i in range(0, len(titles), 50):
                for title, text in wikitext(lang, titles[i:i + 50]):
                    for kind, tex in extract(text):
                        t = school_level(" ".join(tex.split()), kind)
                        if t and (kind, t) not in seen:
                            seen.add((kind, t))
                            fo.write(json.dumps({"lang": lang, "kind": kind, "latex": t, "page": title},
                                                ensure_ascii=False) + "\n")
                            n += 1
                time.sleep(1)
            print(lang, "formulas so far", n, flush=True)
    print("DONE", n)


if __name__ == "__main__":
    main()
