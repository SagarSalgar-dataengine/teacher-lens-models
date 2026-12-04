#!/bin/bash
# VLM round 5 RESUME after the 1 Dec 19:14 reboot. tmux "vlm5b". Log runs/FT_LOG.md (absolute paths everywhere).
# Root causes found on real boards (generic, not one lesson): (1) training boards never showed how teachers lay out
# a board (worked solutions whose lines follow from each other, side sums next to a step, numbered problems, a date,
# two columns); (2) no training board was ever empty: the generator dropped them AND vlm/train.py + vlm/hints.py
# silently dropped every example whose answer is "". Fix: vlm/boardlayout.py + allow_empty / --keep_empty.
# Recipe otherwise identical to ft_v3 (the current reader), so any change comes from the data.
cd ~/teacher-lens
PY=~/uns/bin/python
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
TL=$HOME/teacher-lens
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $TL/runs/FT_LOG.md; }
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
HT=rec_v37o
log "round 5 resume after reboot (training + ft_v5h bench were done)"
NB=iiit_hw_test,stress_real,sarvam_en,him_ivb,him_handwriting,him_words,mozhi_test_mr,wikisource_hi,him_pages,mozhi_test_hi,sarvam_deva,wikisource_mr,marathi_hw_test,booklines_test
$PY -m vlm.bench --model $REPO --adapter runs/ft_v5/final --tag ft_v5h31 --quant $QUANT --hint --only $NB > logs/bench_ft_v5h31.log 2>&1 \
  && log "measured ft_v5h31 (v3.1 hints, non-board sets)" || log "ft_v5h31 measure FAILED"
# the current reader on the two new tests (same hints), for a like-for-like comparison
$PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3h --quant $QUANT --hint --hint_from $HT --only board_layout_test,board_empty_test \
  > logs/bench_ft_v3h_r5.log 2>&1 && log "measured ft_v3h on the new tests" || log "ft_v3h new tests FAILED"
(cd $OCR && PYTHONPATH=. OMP_NUM_THREADS=4 $OP $TL/vlm/score.py --ours $HT > /dev/null 2>>$TL/logs/score.log) && log "scored: runs/VLM_BENCH.md" || log "score FAILED"
python3 lens/empty_score.py ft_v3h ft_v5h > /dev/null && log "empty boards: runs/EMPTY_BOARDS.md"
if [ -d runs/ft_v5/final ]; then
  L=$TL/runs/lesson_class9_timed
  $PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v5h --prompt block --adapter runs/ft_v5/final --hint --hint_file ocr_ours_$HT.json \
    > logs/lesson_ft_v5h.log 2>&1 && log "class-9 read by ft_v5h" || log "class-9 ft_v5h FAILED"
  for t in ft_v3h ft_v5h; do
    echo "== $t" >> runs/R5_CLASS9_MATHCHECK.md
    $OP lens/mathcheck.py $L/board/vlm_$t.json >> runs/R5_CLASS9_MATHCHECK.md 2>&1
  done
  log "class-9 maths check: $(grep -h 'consistent %' runs/R5_CLASS9_MATHCHECK.md | tr '\n' ' ')"
fi
log "ROUND5 DONE"
