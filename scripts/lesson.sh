#!/bin/bash
# Lesson analysis, step 1 (CPU): audio -> transcript; video -> board snapshots -> our OCR. tmux "lesson".
# Waits until the upload is complete (size known). Output: runs/lesson_class9/
cd ~/teacher-lens
V=data/recordings/class9.mp4
O=runs/lesson_class9
mkdir -p $O
until [ "$(stat -c %s $V 2>/dev/null)" = "3893851218" ]; do sleep 30; done
sleep 10
ffprobe -v error -show_entries format=duration:stream=codec_type,codec_name,width,height,sample_rate,channels -of json $V > $O/probe.json
ffmpeg -v error -threads 4 -i $V -vn -ac 1 -ar 16000 -y $O/audio.wav
echo "audio done $(date)"
(cd ~/indic-asr && OMP_NUM_THREADS=6 .venv/bin/python ~/teacher-lens/lens/transcribe.py ~/teacher-lens/$O/audio.wav ~/teacher-lens/$O/probe_asr.json --probe 40 > ~/teacher-lens/$O/probe_asr.log 2>&1) &
(cd ~/indic-doc-ocr && OMP_NUM_THREADS=6 .venv/bin/python ~/teacher-lens/lens/frames.py ~/teacher-lens/$V ~/teacher-lens/$O > ~/teacher-lens/$O/frames.log 2>&1) &
wait
echo "LESSON STEP 1 DONE $(date)"
