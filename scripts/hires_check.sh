#!/bin/bash
# Root-cause test (30 Nov): board pictures at video resolution (lens/board2_hires.py) + reading with / without OCR hints.
# 1) synthetic lessons: tracker decisions unchanged? picture quality vs answer key
# 2) class-9: hi-res states -> OCR v3.7 -> VLM ft_v3h (hint) and ft_v3 (no hint), also no-hint on the old low-res states
cd ~/teacher-lens
OP=~/indic-doc-ocr/.venv/bin/python
PY=~/uns/bin/python
TL=$HOME/teacher-lens
R=$TL/runs/board_eval
LOG=$TL/runs/HIRES_LOG.md
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $LOG; }
log "hires check start"
for s in 0 1 2 3 4 5; do
  D=$TL/data/synth_lessons/s$s
  OMP_NUM_THREADS=8 $OP -m lens.board2_hires $D/lesson.mp4 $R/s$s --out v2h > $R/s$s/v2h.log 2>&1 || { log "v2h FAILED s$s: $(tail -1 $R/s$s/v2h.log)"; continue; }
  (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP $TL/lens/board_score.py $D $R/s$s/v2h --ocr --json $R/s${s}_v2h.json > /dev/null 2>>$R/score_err.log)
done
log "synthetic v2h scored"
L=$TL/runs/lesson_class9_hires
mkdir -p $L
for f in audio.wav transcript.json probe.json transcript.timing.json; do ln -sf $TL/runs/lesson_class9_timed/$f $L/$f; done
OMP_NUM_THREADS=8 $OP -m lens.board2_hires $TL/data/recordings/class9.mp4 $L --out board > $L/board2.log 2>&1 && log "class-9 hi-res tracker done" || { log "class-9 hi-res tracker FAILED"; exit 1; }
(cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP $TL/lens/ocr_states.py $L --rec export/rec_v37o/rec_fp32.onnx --name ocr_ours_rec_v37o.json > $L/ocr37.log 2>&1) && log "class-9 hi-res OCR done"
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
$PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3h --prompt block --adapter runs/ft_v3/final --hint --hint_file ocr_ours_rec_v37o.json > $L/vlm_h.log 2>&1 && log "hi-res read by ft_v3h"
$PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3 --prompt block --adapter runs/ft_v3/final > $L/vlm_nh.log 2>&1 && log "hi-res read by ft_v3 (no hint)"
$PY -m lens.vlm_read $TL/runs/lesson_class9_timed --model $REPO --quant $QUANT --tag ft_v3 --prompt block --adapter runs/ft_v3/final > $L/vlm_lowres_nh.log 2>&1 && log "low-res read by ft_v3 (no hint)"
log "HIRES CHECK DONE"
