"""Which downloaded handwriting fonts (fonts/board_extra, google/fonts OFL / Apache) can draw board maths:
every digit, Latin letter and basic operator must be in the font's character table. Writes USABLE.json.
  cd ~/indic-doc-ocr/fonts/board_extra && ../../.venv/bin/python ~/teacher-lens/vlm/font_check.py
"""
import json

from fontTools.ttLib import TTFont

NEED = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ=+-()[]{}.,:/%^")
EXTRA = set("×÷±→√")
DEVA = set("कखगअआइमराहेो्")

src = json.load(open("SOURCES.json"))
ok = []
for s in src:
    cm = set(chr(c) for c in TTFont(s["file"]).getBestCmap())
    miss = "".join(sorted(NEED - cm))
    print(f"{s['file']:48s} missing {miss[:24]:24s} maths-extra {len(EXTRA & cm)}/5 deva {len(DEVA & cm)}/{len(DEVA)}")
    if not miss:
        ok.append({**s, "deva": len(DEVA & cm) == len(DEVA)})
json.dump(ok, open("USABLE.json", "w"), indent=1)
print(len(ok), "usable of", len(src))
