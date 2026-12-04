#!/bin/bash
# The whole lesson pipeline, timed step by step, on an otherwise idle server -> runs/lesson_class9_timed/LATENCY.md
# usage: lesson_timed.sh [--lid]
cd ~/teacher-lens
OP=~/indic-doc-ocr/.venv/bin/python
PY=~/uns/bin/python
V=$HOME/teacher-lens/data/recordings/class9.mp4
L=$HOME/teacher-lens/runs/lesson_class9_timed
LIDF=${1:-}
mkdir -p $L
T=$L/latency.jsonl
: > $T
step() { local name=$1; shift; local t0=$(date +%s.%N); "$@"; local rc=$?; local t1=$(date +%s.%N);
  echo "{\"step\": \"$name\", \"s\": $(echo "$t1 - $t0" | bc), \"ok\": $([ $rc = 0 ] && echo true || echo false)}" >> $T; return $rc; }
step "audio out of the video" ffmpeg -v error -threads 4 -i $V -vn -ac 1 -ar 16000 -y $L/audio.wav
ffprobe -v error -show_entries format=duration:stream=codec_type,codec_name,width,height,sample_rate,channels -of json $V > $L/probe.json
step "speech to text (VAD, language, decode)" bash -c "cd ~/indic-asr && OMP_NUM_THREADS=8 .venv/bin/python ~/teacher-lens/lens/transcribe.py $L/audio.wav $L/transcript.json --threads 8 $LIDF > $L/transcript.log 2>&1"
step "board tracker (frames, person mask, chalk, events)" bash -c "OMP_NUM_THREADS=8 $OP -m lens.board2 $V $L --out board > $L/board2.log 2>&1"
step "OCR v3.1 on board states" bash -c "cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP ~/teacher-lens/lens/ocr_states.py $L > $L/ocr.log 2>&1"
step "OCR v3.7 on board states (hints)" bash -c "cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP ~/teacher-lens/lens/ocr_states.py $L --rec export/rec_v37o/rec_fp32.onnx --name ocr_ours_rec_v37o.json > $L/ocr37.log 2>&1"
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
step "VLM reads board states (ft_v3h, GPU)" bash -c "$PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v3h --prompt block --adapter runs/ft_v3/final --hint --hint_file ocr_ours_rec_v37o.json > $L/vlm.log 2>&1"
step "OCR/VLM agreement" bash -c "cd ~/indic-doc-ocr && PYTHONPATH=. $OP ~/teacher-lens/lens/agree.py --lesson $L --vlm ft_v3h --ocr_file ocr_ours_rec_v37o.json > $L/agree.log 2>&1"
step "dashboard" bash -c "$OP lens/dashboard.py $L --out dashboard > $L/dashboard.log 2>&1"
$OP lens/latency.py $L | tee $L/LATENCY.md
echo "TIMED DONE"
