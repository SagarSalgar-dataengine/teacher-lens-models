#!/bin/bash
# Fine-tune v1 (2026-11-25, revised after the class-9 video: math boards added). Runs in tmux "vlmft".
#  0. wait: bake-off, text boards, math boards
#  1. catch-up: every bake-off model also on the sets it missed (board / math tests were added later)
#  2. base = best trainable model over the sets every candidate has (scripts/pick_base.py)
#  3. base re-measured through the same loader as the fine-tuned model   4. LoRA fine-tune   5. measure
cd ~/teacher-lens
PY=~/uns/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/FT_LOG.md; }
score() { (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=4 .venv/bin/python ~/teacher-lens/vlm/score.py > /dev/null 2>>~/teacher-lens/logs/score.log); }
until grep -q "BAKE-OFF DONE" runs/BENCH_LOG.md 2>/dev/null; do sleep 120; done
until grep -q "^DONE" logs/board_train.log 2>/dev/null; do sleep 120; done
until grep -q "MATH DATA DONE" logs/math_data.log 2>/dev/null; do sleep 120; done
declare -A Q=([q35_2b]=bf16 [q35_4b]=4bit [g4_e2b]=pre [q3vl_4b]=4bit [g4_e4b]=pre)  # q3vl_8b: does not fit 10 GB
while read tag repo; do
  [ -n "${Q[$tag]}" ] || continue
  if ! ls ~/.cache/huggingface/hub | grep -q "models--${repo//\//--}$"; then  # never re-download only to fill gaps (disk)
    log "catch-up $tag skipped: removed from cache"; continue; fi
  $PY -m vlm.bench --model $repo --tag $tag --quant ${Q[$tag]} > logs/bench_${tag}_catchup.log 2>&1 \
    && log "catch-up $tag done" || log "catch-up $tag FAILED: $(grep -E 'Error' logs/bench_${tag}_catchup.log | tail -1)"
done < runs/models.txt
score
read TAG REPO QUANT < <($PY scripts/pick_base.py)
log "fine-tune base: $TAG $REPO ($QUANT)"
$PY -m vlm.bench --model $REPO --tag ${TAG}_u --quant $QUANT --loader unsloth > logs/bench_${TAG}_u.log 2>&1 || log "base re-measure FAILED"
$PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v1.json --out runs/ft_v1 --dry > logs/ft_v1_dry.log 2>&1 \
  || { log "ft_v1 dry check FAILED: $(grep -E 'Error|empty|no chat' logs/ft_v1_dry.log | tail -1)"; log "FT CHAIN DONE"; exit 1; }
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v1.json --out runs/ft_v1 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v1.log 2>&1; then
  log "trained ft_v1: $(grep -o "'loss': [0-9.]*" logs/ft_v1.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v1/final --tag ft_v1 --quant $QUANT > logs/bench_ft_v1.log 2>&1 \
    && log "measured ft_v1" || log "ft_v1 measure FAILED"
else log "ft_v1 training FAILED: $(grep -E 'Error' logs/ft_v1.log | tail -1)"; fi
score
log "FT CHAIN DONE"
