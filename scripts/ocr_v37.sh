#!/bin/bash
# OCR v3.7 (2026-11-26): v3.6 read its own training boards at 84 but unseen handwriting at 66 -> the cause is too
# few handwriting styles (13 Latin fonts). + 37 open handwriting fonts (training only; the 3 test fonts stay unseen),
# fresh boards, old handwriting weights restored (v3.6 lost 0.6-1.3 there). tmux "ocr37"; log runs/OCR_BOARD_LOG.md
cd ~/teacher-lens
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/OCR_BOARD_LOG.md; }
S=$HOME/teacher-lens/data/boardlines_src
BL=$HOME/teacher-lens/data/board_lines
log "v3.7 start"
# preflight: the training pool has the new fonts, the test pool is unchanged and shares nothing with training
$OP - <<'EOF' || { log "v3.7 preflight FAILED"; exit 1; }
import vlm.boardsynth as b
b.CONTENT_P = 0; b.EXTRA_FONTS = True; b._init(0, False); tr = (list(b.S["latin_fonts"]), list(b.S["deva_fonts"]))
b._init(1, True); te = (list(b.S["latin_fonts"]), list(b.S["deva_fonts"]))
assert len(tr[0]) == 13 + 37, len(tr[0])
assert not set(tr[0]) & set(te[0]) and not set(tr[1]) & set(te[1]), "test font in training pool"
assert te[0] == b.TEST_LATIN and te[1] == b.TEST_DEVA
from pathlib import Path
for f in tr[0] + tr[1]:
    assert (b.OCR / "fonts" / f).exists(), f
print("preflight ok: train latin", len(tr[0]), "deva", len(tr[1]), "| test", te)
EOF
log "preflight ok: 50 Latin + 8 Devanagari training fonts, test fonts unseen"
G="nice -n 10 env OMP_NUM_THREADS=1 $OP -m vlm.boardsynth --extra_fonts --seed_offset 8000000000 --workers 8"
gen() { [ -d $S/$1 ] || $G --n $2 --out $S/$1 "${@:3}" > logs/bl_$1.log 2>&1 || { log "generate $1 FAILED"; exit 1; }; }
gen train_math2 15000 --math 0.8
gen train_content2 12000 --content 0.55 --math 0.1
gen train_text2 10000
for k in text math content; do
  (cd $OCR && PYTHONPATH=. nice -n 10 $OP ~/teacher-lens/vlm/board_lines.py --boards $S/train_${k}2 --out $BL/train_${k}2 --seed 2) \
    > logs/bl_lines_train_${k}2.log 2>&1 && log "train lines ${k}2: $(tail -1 logs/bl_lines_train_${k}2.log)" \
    || { log "train lines ${k}2 FAILED"; exit 1; }
done
cd $OCR
if PYTHONPATH=. $OP -m ocr.train --mix configs/mix_v37_open.json --out runs/rec_v37o --init runs/rec_v36o/best.pt \
     --lr 2e-4 --steps 30000 --workers 16 > logs/rec_v37o.log 2>&1 && \
   PYTHONPATH=. CUDA_VISIBLE_DEVICES= $OP -m ocr.export --ckpt runs/rec_v37o/best.pt --val data/synth/val --out export/rec_v37o --n 300 >> logs/rec_v37o.log 2>&1; then
  log "trained + exported rec_v37o: $(grep 'best val' logs/rec_v37o.log | tail -1)"
  PYTHONPATH=. OMP_NUM_THREADS=8 $OP -m eval.suite --model export/rec_v37o/rec_fp32.onnx > logs/rec_v37o_suite.log 2>&1
  $OP - <<'EOF' | tee -a ~/teacher-lens/runs/OCR_BOARD_LOG.md
import json, sys
sys.path.insert(0, "/home/sagar/teacher-lens")
from vlm.mathform import FRAC
from eval.suite import score
a, m, b = (json.load(open(f"runs/suite_{t}.json")) for t in ("rec_v31o", "rec_v36o", "rec_v37o"))
print("\n| set | v3.1 (in use) | v3.6 | v3.7 | v3.7 vs v3.1 |\n|---|---|---|---|---|")
loss = []
for k in sorted(b):
    if k in a:
        d = b[k]["chrf++"] - a[k]["chrf++"]
        if d < -0.5:
            loss.append(k)
        print(f"| {k} | {a[k]['chrf++']:.1f} | {m.get(k, {}).get('chrf++', float('nan')):.1f} | {b[k]['chrf++']:.1f} | {d:+.1f}{'  LOSS' if d < -0.5 else ''} |")
g = json.load(open("data/eval/board_lines_math/gt.json"))
for t in ("rec_v36o", "rec_v37o"):
    h = json.load(open(f"runs/suite_{t}_board_lines_math.json"))
    fr = [i for i, x in enumerate(g) if FRAC in x]
    nf = [i for i in range(len(g)) if i not in fr]
    print(f"\n{t} board maths: lines with a stacked fraction ({len(fr)}): {score([h[i] for i in fr], [g[i] for i in fr])['chrf++']:.1f}"
          f" | without ({len(nf)}): {score([h[i] for i in nf], [g[i] for i in nf])['chrf++']:.1f}")
print("\nverdict: " + ("v3.7 WINS everywhere (no loss > 0.5): can be switched on" if not loss else
                       f"v3.7 NOT switched on: loss on {', '.join(loss)}"))
EOF
else log "rec_v37o training/export FAILED: $(grep -E 'Error' logs/rec_v37o.log | tail -1)"; fi
log "OCR V37 DONE"
