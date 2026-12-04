#!/bin/bash
# Finish the bake-off after it stopped on a full disk (25 Nov 19:38): the two Gemma models, then mark it done.
# Runs in tmux "vlmbench2". Same helpers as bench_chain.sh (log / score / room / run), loaded from it.
cd ~/teacher-lens
eval "$(sed -n '/^PY=/,/^log() /p;/^score() /p;/^room() {/,/^}$/p;/^run() {/,/^}$/p' scripts/bench_chain.sh)"
log "bake-off resumed (disk freed)"
run g4_e2b  unsloth/gemma-4-E2B-it-unsloth-bnb-4bit        pre  9
run g4_e4b  unsloth/gemma-4-E4B-it-unsloth-bnb-4bit        pre  11
score
log "BAKE-OFF DONE"
