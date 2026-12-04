#!/bin/bash
# After both fine-tunes (GPU free): the class-9 boards read again by the base model and each fine-tuned version,
# in the format they were trained with, then the dashboard rebuilt with them as extra columns. tmux "lensft".
cd ~/teacher-lens
PY=~/uns/bin/python
L=runs/lesson_class9
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/FT_LOG.md; }
until grep -q "FT2 CHAIN DONE" runs/FT_LOG.md 2>/dev/null; do sleep 120; done
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed 's/fine-tune base: //; s/[()]//g')
read_board() {  # TAG ARGS...
  local t=$1; shift
  $PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag $t --prompt block "$@" > logs/lesson_$t.log 2>&1 \
    && log "class-9 boards read by $t" || log "class-9 read $t FAILED: $(grep -E 'Error' logs/lesson_$t.log | tail -1)"
}
read_board ${TAG}_base --loader unsloth                                      # same prompt / loader, no fine-tune: the fair "before"
[ -d runs/ft_v1/final ] && read_board ft_v1 --adapter runs/ft_v1/final
[ -d runs/ft_v2/final ] && read_board ft_v2 --adapter runs/ft_v2/final
[ -d runs/ft_v2/final ] && read_board ft_v2h --adapter runs/ft_v2/final --hint
python3 lens/dashboard.py $L --out dashboard_next > logs/dashboard.log 2>&1 && log "dashboard rebuilt" || log "dashboard FAILED"
log "LESSON AFTER FT DONE"
