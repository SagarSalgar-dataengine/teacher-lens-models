#!/bin/bash
# VLM round 2 (ft_v3), 2026-11-26 night. tmux "vlm2". Log runs/FT_LOG.md.
#  - boards only from the corrected generator (occlusion on real chalk; text / maths / formulas; 50 fonts, test unseen)
#  - OCR hints from the best BOARD reader (v3.7 or v3.6, whichever reads board maths better), on fresh boards, 35% of
#    them replaced by real failure types (ft_v2h looped on a garbage hint on a class-9 board)
#  - measured with / without hints on every set incl. the corrected *_v2 board tests (ft_v2 / ft_v2h re-measured on
#    them too, like for like), repetition loops counted; class-9 boards re-read; ONLY dashboard_next rebuilt
cd ~/teacher-lens
PY=~/uns/bin/python
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/FT_LOG.md; }
S=$HOME/teacher-lens/data/boardlines_src
L=runs/lesson_class9
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed 's/fine-tune base: //; s/[()]//g')
log "round 2 start (base $REPO $QUANT): fresh hint boards"
# fresh boards for hints, never seen by any OCR (own seed range), made while the OCR trains (6 workers, low priority)
G="nice -n 15 env OMP_NUM_THREADS=1 $OP -m vlm.boardsynth --extra_fonts --seed_offset 9000000000 --workers 6"
for spec in "vlmhint_text 3000" "vlmhint_math 3000 --math 0.8" "vlmhint_content 3000 --content 0.55 --math 0.1"; do
  set -- $spec
  [ -d $S/$1 ] || $G --n $2 --out $S/$1 "${@:3}" > logs/bl_$1.log 2>&1 || { log "generate $1 FAILED"; log "ROUND2 DONE"; exit 1; }
done
log "hint boards ready; waiting for OCR v3.7"
until grep -q "OCR V37 DONE" runs/OCR_BOARD_LOG.md 2>/dev/null; do sleep 120; done
# the board reader for hints: whichever of v3.7 / v3.6 reads board maths better (both far ahead of v3.1 on boards)
HT=$($OP - <<'EOF'
import json, os
b = {}
for t in ("rec_v37o", "rec_v36o"):
    f = os.path.expanduser(f"~/indic-doc-ocr/runs/suite_{t}.json")
    if os.path.exists(f):
        b[t] = json.load(open(f))["board_lines_math"]["chrf++"]
print(max(b, key=b.get))
EOF
)
HREC=export/$HT/rec_fp32.onnx
log "hint reader: $HT"
for k in text math content; do
  for p in 0 1 2 3; do
    (cd $OCR && PYTHONPATH=. nice -n 10 $OP ~/teacher-lens/vlm/hints.py --src $S/vlmhint_$k --kind block \
       --out ~/teacher-lens/data/hinted/board_v3_$k --rec $HREC --corrupt 0.35 --seed 3 --part $p --parts 4 --threads 2) \
      > logs/hints_v3_${k}_$p.log 2>&1 &
  done
  wait
  grep -h "hint kinds" logs/hints_v3_${k}_*.log | head -1 | sed "s/^/  $k: /" | tee -a runs/FT_LOG.md
done
mkdir -p data/hinted/board_v3
for k in text math content; do for f in data/hinted/board_v3_$k/*.parquet; do cp $f data/hinted/board_v3/${k}_$(basename $f); done; done
n=$(ls data/hinted/board_v3/*.parquet 2>/dev/null | wc -l)
[ "$n" = 12 ] || { log "hinted boards incomplete ($n of 12 parts)"; log "ROUND2 DONE"; exit 1; }
log "hinted boards: 12 parts"
# our OCR (the hint reader, and v3.1 for the old models) on the board tests -> hint files for the benchmark
for t in board_test board_text_test_v2 board_math_test_v2 board_content_test_v2; do
  (cd $OCR && PYTHONPATH=. $OP ~/teacher-lens/vlm/ours_on.py $t $HREC $HT) >> logs/ours_on.log 2>&1
  [ -f runs/ours_$t.json ] || (cd $OCR && PYTHONPATH=. $OP ~/teacher-lens/vlm/ours_on.py $t) >> logs/ours_on.log 2>&1
done
log "OCR hint files for board tests made ($HT + v3.1)"
$PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v3.json --out runs/ft_v3_dry --dry --batch 1 --accum 8 \
  > logs/ft_v3_dry.log 2>&1 && rm -rf runs/ft_v3_dry \
  || { log "ft_v3 dry check FAILED: $(grep -E 'Error|empty' logs/ft_v3_dry.log | tail -1)"; log "ROUND2 DONE"; exit 1; }
log "ft_v3 dry check ok: $(grep -o 'TRAINER OK.*' logs/ft_v3_dry.log)"
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v3.json --out runs/ft_v3 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v3.log 2>&1; then
  log "trained ft_v3: $(grep -o "'loss': '[0-9.]*'" logs/ft_v3.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3h --quant $QUANT --hint --hint_from $HT > logs/bench_ft_v3h.log 2>&1 \
    && log "measured ft_v3h (hints from $HT)" || log "ft_v3h measure FAILED"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3 --quant $QUANT > logs/bench_ft_v3.log 2>&1 \
    && log "measured ft_v3 (no hint)" || log "ft_v3 measure FAILED"
else log "ft_v3 training FAILED: $(grep -E 'Error' logs/ft_v3.log | tail -1)"; fi
# like for like on the corrected tests: ft_v2 as before (v3.1 hints), and ft_v2 with the new hint reader
V2=board_text_test_v2,board_math_test_v2,board_content_test_v2
$PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2 --quant $QUANT --only $V2 > logs/bench_ft_v2_v2sets.log 2>&1
$PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2h --quant $QUANT --hint --only $V2 > logs/bench_ft_v2h_v2sets.log 2>&1
log "ft_v2 / ft_v2h measured on the corrected board tests"
(cd $OCR && PYTHONPATH=. OMP_NUM_THREADS=4 $OP ~/teacher-lens/vlm/score.py --ours $HT > /dev/null 2>>~/teacher-lens/logs/score.log) \
  && log "scored (ours = $HT): runs/VLM_BENCH.md" || log "score FAILED"
# class-9 boards: the new board OCR, then ft_v3 with and without its hints; only dashboard_next is rebuilt
(cd $OCR && PYTHONPATH=. $OP ~/teacher-lens/lens/ocr_states.py ~/teacher-lens/$L --rec $HREC --name ocr_ours_$HT.json) > logs/lesson_ocr_$HT.log 2>&1 \
  && log "class-9 boards read by OCR $HT" || log "class-9 OCR $HT FAILED"
if [ -d runs/ft_v3/final ]; then
  $PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3 --prompt block --adapter runs/ft_v3/final > logs/lesson_ft_v3.log 2>&1 \
    && log "class-9 read by ft_v3" || log "class-9 ft_v3 FAILED"
  $PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3h --prompt block --adapter runs/ft_v3/final --hint --hint_file ocr_ours_$HT.json \
    > logs/lesson_ft_v3h.log 2>&1 && log "class-9 read by ft_v3h" || log "class-9 ft_v3h FAILED"
fi
python3 lens/dashboard.py $L --out dashboard_next > logs/dashboard_next.log 2>&1 && log "dashboard_next rebuilt (showcase untouched)" || log "dashboard_next FAILED"
log "ROUND2 DONE"
