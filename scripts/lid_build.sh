#!/bin/bash
# Hindi / Marathi / English language choice for lesson sentences: features on public labelled clips, fit, test table
cd ~/indic-asr
PY=.venv/bin/python
F=$HOME/teacher-lens/runs/lid
M=data/manifests
mkdir -p $F
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $HOME/teacher-lens/runs/LID_LOG.md; }
log "LID features start"
run() { [ -s $F/$3 ] && grep -q . $F/$3 || OMP_NUM_THREADS=3 nice -n 5 $PY ~/teacher-lens/lens/lid.py feat $M/$1 $2 $F/$3 --skip $4 > ~/teacher-lens/logs/lid_$3.log 2>&1; }
# fit: IndicVoices valid (first part), Kathbath valid, Svarah (first part)
run indicvoices_hi_valid.jsonl 600 fit_iv_hi.jsonl 0 &
run indicvoices_mr_valid.jsonl 600 fit_iv_mr.jsonl 0 &
run kathbath_hi_valid.jsonl 300 fit_kb_hi.jsonl 0 &
run kathbath_mr_valid.jsonl 300 fit_kb_mr.jsonl 0 &
run svarah_en_test.jsonl 400 fit_svarah_en.jsonl 0 &
# test: IndicVoices valid (a later part: other recordings), FLEURS test (never seen), Svarah (a later part)
run indicvoices_hi_valid.jsonl 600 test_indicvoices_hi.jsonl 3000 &
run indicvoices_mr_valid.jsonl 600 test_indicvoices_mr.jsonl 2400 &
run fleurs_hi_test.jsonl 300 test_fleurs_hi.jsonl 0 &
run fleurs_mr_test.jsonl 300 test_fleurs_mr.jsonl 0 &
run svarah_en_test.jsonl 400 test_svarah_en.jsonl 4000 &
wait
for f in $F/*.jsonl; do echo "  $(basename $f): $(wc -l < $f)"; done | tee -a $HOME/teacher-lens/runs/LID_LOG.md
$PY ~/teacher-lens/lens/lid.py fit $F 2>&1 | tail -n 20 | tee -a $HOME/teacher-lens/runs/LID_LOG.md
log "LID DONE"
