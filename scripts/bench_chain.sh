#!/bin/bash
# Zero-shot VLM bake-off (2026-11-25): every candidate reads the same sampled test images as our OCR.
# Runs in tmux "vlmbench" on the server. Report: runs/VLM_BENCH.md (re-scored after every model).
cd ~/teacher-lens
PY=~/uns/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date '+%d %b %H:%M') $*" | tee -a runs/BENCH_LOG.md; }
score() { (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=4 .venv/bin/python ~/teacher-lens/vlm/score.py > /dev/null 2>>~/teacher-lens/logs/score.log); }
# disk guard: downloaded base models are public and can be fetched again; if space is short, the
# lowest-scoring already-tested one is removed from the download cache (never our own models)
room() {  # NEED_GB
  while [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -lt "$1" ]; do
    victim=$($PY scripts/worst_model.py) || { log "disk full and nothing to free; stop"; exit 1; }
    log "free disk: removing cached $victim"
    $PY -c "import sys; from huggingface_hub import scan_cache_dir as s; c=s(); [c.delete_revisions(*[r.commit_hash for r in x.revisions]).execute() for x in c.repos if x.repo_id==sys.argv[1]]" "$victim"
  done
}
run() {  # TAG REPO QUANT SIZE_GB
  if [ -f runs/pred_$1/him_ivb.json ]; then return; fi
  room $(( $4 + 10 ))
  ~/uns/bin/hf download "$2" > logs/dl_$1.log 2>&1 || { log "$1 download FAILED"; return; }
  echo "$1 $2" >> runs/models.txt
  if $PY -m vlm.bench --model "$2" --tag $1 --quant $3 > logs/bench_$1.log 2>&1; then log "$1 ($2, $3) tested"
  else log "$1 ($2) FAILED: $(grep -E 'Error|error' logs/bench_$1.log | tail -1)"; fi
  score
}
log "bake-off start"
run q35_2b  Qwen/Qwen3.5-2B                                bf16 5
run q35_4b  Qwen/Qwen3.5-4B                                4bit 10
run g4_e2b  unsloth/gemma-4-E2B-it-unsloth-bnb-4bit        pre  9
run q3vl_8b unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit  pre  8
run q3vl_4b Qwen/Qwen3-VL-4B-Instruct                      4bit 9
run g4_e4b  unsloth/gemma-4-E4B-it-unsloth-bnb-4bit        pre  11
score
log "BAKE-OFF DONE"
