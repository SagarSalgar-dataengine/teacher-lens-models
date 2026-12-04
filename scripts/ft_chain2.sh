#!/bin/bash
# Fine-tune v2 (OCR hints), after v1 and the hint data. Runs in tmux "vlmft2".
cd ~/teacher-lens
PY=~/uns/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/FT_LOG.md; }
score() { (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=4 .venv/bin/python ~/teacher-lens/vlm/score.py > /dev/null 2>>~/teacher-lens/logs/score.log); }
until grep -q "FT CHAIN DONE" runs/FT_LOG.md 2>/dev/null; do sleep 120; done
until [ -f logs/hint_data.done ]; do sleep 120; done
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed 's/fine-tune base: //; s/[()]//g')
log "v2 base: $TAG $REPO $QUANT"
$PY -m vlm.bench --model $REPO --tag ${TAG}_uh --quant $QUANT --loader unsloth --hint > logs/bench_${TAG}_uh.log 2>&1 \
  && log "measured base with hints (${TAG}_uh)" || log "base+hints measure FAILED"
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v2.json --out runs/ft_v2 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v2.log 2>&1; then
  log "trained ft_v2: $(grep -o "'loss': [0-9.]*" logs/ft_v2.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2h --quant $QUANT --hint > logs/bench_ft_v2h.log 2>&1 \
    && log "measured ft_v2 with hints (ft_v2h)" || log "ft_v2h measure FAILED"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v2/final --tag ft_v2 --quant $QUANT > logs/bench_ft_v2.log 2>&1 \
    && log "measured ft_v2 without hints" || log "ft_v2 measure FAILED"
else log "ft_v2 training FAILED: $(grep -E 'Error' logs/ft_v2.log | tail -1)"; fi
score
log "FT2 CHAIN DONE"
