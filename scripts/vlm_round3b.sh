#!/bin/bash
# VLM round 3, continued after the 30 Nov server restart: resume ft_v4 from checkpoint-1000, then the same measurements.
# Same recipe as ft_v3, one change: hints now also include "the OCR read nothing" (5th failure type), because
# ft_v3h looped on the nearly empty final class-9 board when the v3.7 OCR returned an empty hint.
cd ~/teacher-lens
PY=~/uns/bin/python
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
TL=$HOME/teacher-lens
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $TL/runs/FT_LOG.md; }
S=$TL/data/boardlines_src
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
HT=rec_v37o
B=board_test,board_text_test_v2,board_math_test_v2,board_content_test_v2
log "round 3 resumed after server restart: ft_v4 from checkpoint-1000 (of 2500)"
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v4.json --out runs/ft_v4 --resume runs/ft_v4/checkpoint-1000 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v4_resume.log 2>&1; then
  log "trained ft_v4: $(grep -o "\x27loss\x27: \x27[0-9.]*\x27" logs/ft_v4_resume.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4h --quant $QUANT --hint --hint_from $HT > logs/bench_ft_v4h.log 2>&1 \
    && log "measured ft_v4h (hints $HT)" || log "ft_v4h measure FAILED"
  NB=iiit_hw_test,stress_real,sarvam_en,him_ivb,him_handwriting,him_words,mozhi_test_mr,wikisource_hi,him_pages,mozhi_test_hi,sarvam_deva,wikisource_mr,marathi_hw_test,booklines_test
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4h31 --quant $QUANT --hint --only $NB > logs/bench_ft_v4h31.log 2>&1 \
    && log "measured ft_v4h31 (v3.1 hints, non-board sets)" || log "ft_v4h31 measure FAILED"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4he --quant $QUANT --hint --hint_from empty --only $B > logs/bench_ft_v4he.log 2>&1 \
    && log "measured ft_v4he (EMPTY hints)" || log "ft_v4he measure FAILED"
else log "ft_v4 training FAILED: $(grep -E Error logs/ft_v4_resume.log | tail -1)"; fi
$PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3he --quant $QUANT --hint --hint_from empty --only $B > logs/bench_ft_v3he.log 2>&1 \
  && log "measured ft_v3he (EMPTY hints)" || log "ft_v3he measure FAILED"
$PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3h31 --quant $QUANT --hint --only him_pages,mozhi_test_hi,sarvam_deva,wikisource_mr,marathi_hw_test,booklines_test > logs/bench_ft_v3h31b.log 2>&1 \
  && log "measured ft_v3h31 on the remaining non-board sets" || log "ft_v3h31 rest FAILED"
(cd $OCR && PYTHONPATH=. OMP_NUM_THREADS=4 $OP $TL/vlm/score.py --ours $HT > /dev/null 2>>$TL/logs/score.log) && log "scored: runs/VLM_BENCH.md" || log "score FAILED"
if [ -d runs/ft_v4/final ]; then
  $PY -m lens.vlm_read runs/lesson_class9_v2 --model $REPO --quant $QUANT --tag ft_v4h --prompt block --adapter runs/ft_v4/final --hint --hint_file ocr_ours_$HT.json \
    > logs/lesson_v2_ft_v4h.log 2>&1 && log "class-9 (tracker v2) read by ft_v4h; loops: $(python3 -c "import json;print([x[\"file\"] for x in json.load(open(\"runs/lesson_class9_v2/board/vlm_ft_v4h.json\")) if x.get(\"loop\")])")" || log "class-9 ft_v4h FAILED"
fi
log "ROUND3 DONE"
