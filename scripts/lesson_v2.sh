#!/bin/bash
# class-9 with board tracker v2 -> runs/lesson_class9_v2 (transcript etc. linked from runs/lesson_class9, which stays as is)
cd ~/teacher-lens
OP=~/indic-doc-ocr/.venv/bin/python
PY=~/uns/bin/python
A=$HOME/teacher-lens/runs/lesson_class9
L=$HOME/teacher-lens/runs/lesson_class9_v2
mkdir -p $L
for f in audio.wav transcript.json probe.json probe_asr.json keyframes.json TIMELINE.md; do [ -e $L/$f ] || ln -s $A/$f $L/$f; done
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $HOME/teacher-lens/runs/BOARD_V2_LOG.md; }
log "class-9 board tracker v2 start"
OMP_NUM_THREADS=8 $OP -m lens.board2 data/recordings/class9.mp4 $L --out board > logs/board2_class9.log 2>&1 \
  && log "tracked: $(tail -n 1 logs/board2_class9.log)" || { log "tracker FAILED: $(tail -n 2 logs/board2_class9.log)"; exit 1; }
$OP -m lens.real_check $A/board $L/board 2>/dev/null | tee -a $HOME/teacher-lens/runs/BOARD_V2_LOG.md
(cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP ~/teacher-lens/lens/ocr_states.py $L) > logs/ocr_class9_v2.log 2>&1 && log "OCR v3.1 read"
(cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP ~/teacher-lens/lens/ocr_states.py $L --rec export/rec_v37o/rec_fp32.onnx --name ocr_ours_rec_v37o.json) > logs/ocr37_class9_v2.log 2>&1 && log "OCR v3.7 read (hints)"
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
$PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3h --prompt block --adapter runs/ft_v3/final --hint --hint_file ocr_ours_rec_v37o.json \
  > logs/lesson_v2_ft_v3h.log 2>&1 && log "read by ft_v3h" || log "ft_v3h FAILED: $(tail -n 2 logs/lesson_v2_ft_v3h.log)"
$OP lens/dashboard.py $L --out dashboard_next > logs/dashboard_v2.log 2>&1 && log "dashboard built: $L/dashboard_next" || log "dashboard FAILED: $(tail -n 2 logs/dashboard_v2.log)"
log "LESSON V2 DONE"
