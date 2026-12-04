#!/bin/bash
# Fine-tune (2026-11-26 00:40), after ft_v1 failed (trainer refused the custom dataset; fixed in vlm/train.py and the
# --dry check now runs 2 real training steps). Measured 10.7 s/step, so one run of 2500 steps is ~7.5 h: only v2 is
# trained (its mix holds all of v1 + OCR-hint data); measured with and without the hint. tmux "vlmft3".
cd ~/teacher-lens
PY=~/uns/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/FT_LOG.md; }
score() { (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=4 .venv/bin/python ~/teacher-lens/vlm/score.py > /dev/null 2>>~/teacher-lens/logs/score.log); }
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed 's/fine-tune base: //; s/[()]//g')
log "v2 restart: base $TAG $REPO $QUANT (v1 skipped: 7.5 h per run)"
$PY -m vlm.bench --model $REPO --tag ${TAG}_uh --quant $QUANT --loader unsloth --hint > logs/bench_${TAG}_uh.log 2>&1 \
  && log "measured base with hints (${TAG}_uh)" || log "base+hints measure FAILED"
$PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v2.json --out runs/ft_v2_dry --dry --batch 1 --accum 8 \
  > logs/ft_v2_dry.log 2>&1 && rm -rf runs/ft_v2_dry \
  || { log "ft_v2 dry check FAILED: $(grep -E 'Error|empty' logs/ft_v2_dry.log | tail -1)"; log "FT2 CHAIN DONE"; exit 1; }
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v2.json --out runs/ft_v2 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v2.log 2>&1; then
  log "trained ft_v2: $(grep -o "'loss': '[0-9.]*'" logs/ft_v2.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2h --quant $QUANT --hint > logs/bench_ft_v2h.log 2>&1 \
    && log "measured ft_v2h (with OCR hint)" || log "ft_v2h measure FAILED"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2 --quant $QUANT > logs/bench_ft_v2.log 2>&1 \
    && log "measured ft_v2 (no hint)" || log "ft_v2 measure FAILED"
else log "ft_v2 training FAILED: $(grep -E 'Error' logs/ft_v2.log | tail -1)"; fi
score
log "FT2 CHAIN DONE"
