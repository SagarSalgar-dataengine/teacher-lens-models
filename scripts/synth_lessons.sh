#!/bin/bash
# synthetic test lessons for the board tracker (lens/synth_lesson.py), seeds 0-5
cd ~/teacher-lens
OP=~/indic-doc-ocr/.venv/bin/python
for s in 0 1 2 3 4 5; do
  nice -n 5 env OMP_NUM_THREADS=2 $OP -m lens.synth_lesson data/synth_lessons/s$s --seed $s > logs/synth_s$s.log 2>&1 &
done
wait
echo SYNTH DONE
