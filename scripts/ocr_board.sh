#!/bin/bash
# Our OCR on boards (2026-11-26): teach the line reader board writing incl. maths / formulas. tmux "ocrboard".
#  1. test boards v2 (held-out fonts; occlusion rule on real chalk pixels; same images for maths / formulas, corrected
#     answers) -> VLM block tests *_v2 and OCR line tests board_lines_{text,math,content}
#  2. training boards with line positions -> line crops (compact maths spelling, vlm/mathform.py)
#  3. baseline rec_v31o on the new line tests   4. train rec_v36o from rec_v31o (alphabet +33 symbols)
#  5. export, full OCR suite (no regression allowed elsewhere), report
cd ~/teacher-lens
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
G="nice -n 10 env OMP_NUM_THREADS=1 $OP -m vlm.boardsynth"
L() { (cd $OCR && PYTHONPATH=. nice -n 10 $OP ~/teacher-lens/vlm/board_lines.py "$@"); }
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/OCR_BOARD_LOG.md; }
S=$HOME/teacher-lens/data/boardlines_src   # absolute: L() runs inside the OCR project
BL=$HOME/teacher-lens/data/board_lines
mkdir -p $S logs
log "start"
gen() {  # NAME N ARGS...
  local n=$1 k=$2; shift 2
  [ -d $S/$n ] || $G --n $k --out $S/$n --workers 8 "$@" > logs/bl_$n.log 2>&1 || { log "generate $n FAILED"; exit 1; }
}
gen test_text 300 --test
gen test_math 200 --test --math 0.8
gen test_content 300 --test --content 0.55 --math 0.1
for k in text math content; do
  $OP -m vlm.export_board_test $S/test_$k board_${k}_test_v2 > /dev/null 2>&1 || log "export board_${k}_test_v2 FAILED"
  L --boards $S/test_$k --out $BL/test_$k --test board_lines_$k > logs/bl_lines_test_$k.log 2>&1 \
    && log "line test board_lines_$k: $(tail -1 logs/bl_lines_test_$k.log)" || log "line test $k FAILED"
done
gen train_text 10000
gen train_math 10000 --math 0.8
gen train_content 12000 --content 0.55 --math 0.1
for k in text math content; do
  L --boards $S/train_$k --out $BL/train_$k --seed 1 > logs/bl_lines_train_$k.log 2>&1 \
    && log "train lines $k: $(tail -1 logs/bl_lines_train_$k.log)" || { log "train lines $k FAILED"; exit 1; }
done
log "BOARD LINE DATA DONE"
cd $OCR
PYTHONPATH=. OMP_NUM_THREADS=8 $OP -m eval.suite --model export/rec_v31o/rec_fp32.onnx --tag rec_v31o \
  --only board_lines_text,board_lines_math,board_lines_content > ~/teacher-lens/logs/bl_base_suite.log 2>&1
log "baseline rec_v31o: $(grep board_lines ~/teacher-lens/logs/bl_base_suite.log | sed 's/, .cer.*//' | tr '\n' ' ')"
if PYTHONPATH=. $OP -m ocr.train --mix configs/mix_v36_open.json --out runs/rec_v36o --init runs/rec_v31o/best.pt \
     --lr 3e-4 --steps 15000 --workers 16 > logs/rec_v36o.log 2>&1 && \
   PYTHONPATH=. CUDA_VISIBLE_DEVICES= $OP -m ocr.export --ckpt runs/rec_v36o/best.pt --val data/synth/val --out export/rec_v36o --n 300 >> logs/rec_v36o.log 2>&1; then
  log "trained + exported rec_v36o"
  PYTHONPATH=. OMP_NUM_THREADS=8 $OP -m eval.suite --model export/rec_v36o/rec_fp32.onnx > logs/rec_v36o_suite.log 2>&1
  log "suite rec_v36o done"
  $OP - <<'EOF' | tee -a ~/teacher-lens/runs/OCR_BOARD_LOG.md
import json
a = json.load(open("runs/suite_rec_v31o.json")); b = json.load(open("runs/suite_rec_v36o.json"))
print("\n| set | rec_v31o (now) | rec_v36o (boards) | change |\n|---|---|---|---|")
for k in sorted(b):
    if k in a:
        d = b[k]["chrf++"] - a[k]["chrf++"]
        print(f"| {k} | {a[k]['chrf++']:.1f} | {b[k]['chrf++']:.1f} | {d:+.1f}{'  LOSS' if d < -0.5 else ''} |")
EOF
else log "rec_v36o training/export FAILED: $(grep -E 'Error' logs/rec_v36o.log | tail -1)"; fi
log "OCR BOARD DONE"
