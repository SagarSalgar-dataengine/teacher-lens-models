#!/bin/bash
# VLM round 3 (ft_v4), 2026-11-28 night. tmux "vlm3". Log runs/FT_LOG.md (absolute paths everywhere).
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
HREC=export/$HT/rec_fp32.onnx
log "round 3 start (base $REPO $QUANT): hints with the empty-OCR case, reader $HT"
for k in text math content; do
  for p in 0 1 2 3; do
    (cd $OCR && PYTHONPATH=. nice -n 10 $OP $TL/vlm/hints.py --src $S/vlmhint_$k --kind block \
       --out $TL/data/hinted/board_v4_$k --rec $HREC --corrupt 0.35 --seed 4 --part $p --parts 4 --threads 2) \
      > $TL/logs/hints_v4_${k}_$p.log 2>&1 &
  done
  wait
  grep -h "hint kinds" $TL/logs/hints_v4_${k}_*.log | head -1 | sed "s/^/  $k: /" | tee -a $TL/runs/FT_LOG.md
done
mkdir -p data/hinted/board_v4
for k in text math content; do for f in data/hinted/board_v4_$k/*.parquet; do cp $f data/hinted/board_v4/${k}_$(basename $f); done; done
n=$(ls data/hinted/board_v4/*.parquet 2>/dev/null | wc -l)
[ "$n" = 12 ] || { log "hinted boards incomplete ($n of 12 parts)"; log "ROUND3 DONE"; exit 1; }
log "hinted boards: 12 parts"
# empty-hint stress test files: every board test image gets an empty OCR reading
B=board_test,board_text_test_v2,board_math_test_v2,board_content_test_v2
python3 - <<PYEOF
import json
for s in "$B".split(","):
    n = len(json.load(open(f"$TL/runs/ours_${HT}_{s}.json")))
    json.dump([""] * n, open(f"$TL/runs/ours_empty_{s}.json", "w"))
PYEOF
$PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v4.json --out runs/ft_v4_dry --dry --batch 1 --accum 8 \
  > logs/ft_v4_dry.log 2>&1 && rm -rf runs/ft_v4_dry \
  || { log "ft_v4 dry check FAILED: $(grep -E "Error|empty" logs/ft_v4_dry.log | tail -1)"; log "ROUND3 DONE"; exit 1; }
log "ft_v4 dry check ok: $(grep -o "TRAINER OK.*" logs/ft_v4_dry.log)"
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v4.json --out runs/ft_v4 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v4.log 2>&1; then
  log "trained ft_v4: $(grep -o "\x27loss\x27: \x27[0-9.]*\x27" logs/ft_v4.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4h --quant $QUANT --hint --hint_from $HT > logs/bench_ft_v4h.log 2>&1 \
    && log "measured ft_v4h (hints $HT)" || log "ft_v4h measure FAILED"
  NB=iiit_hw_test,stress_real,sarvam_en,him_ivb,him_handwriting,him_words,mozhi_test_mr,wikisource_hi,him_pages,mozhi_test_hi,sarvam_deva,wikisource_mr,marathi_hw_test,booklines_test
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4h31 --quant $QUANT --hint --only $NB > logs/bench_ft_v4h31.log 2>&1 \
    && log "measured ft_v4h31 (v3.1 hints, non-board sets)" || log "ft_v4h31 measure FAILED"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v4/final --tag ft_v4he --quant $QUANT --hint --hint_from empty --only $B > logs/bench_ft_v4he.log 2>&1 \
    && log "measured ft_v4he (EMPTY hints)" || log "ft_v4he measure FAILED"
else log "ft_v4 training FAILED: $(grep -E Error logs/ft_v4.log | tail -1)"; fi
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
