#!/bin/bash
# board tracker v1 (lens/board.py) vs v2 (lens/board2.py) on the synthetic lessons; scores -> runs/board_eval/
# usage: board_eval.sh [seeds...]   (default 0-5)
cd ~/teacher-lens
OP=~/indic-doc-ocr/.venv/bin/python
R=$HOME/teacher-lens/runs/board_eval
mkdir -p $R
SEEDS=${@:-0 1 2 3 4 5}
for s in $SEEDS; do
  D=$HOME/teacher-lens/data/synth_lessons/s$s
  T=$R/s$s
  mkdir -p $T/v1/frames
  if [ ! -f $T/v1/board/states.json ]; then
    ffmpeg -v error -i $D/lesson.mp4 -vf fps=1/2 -q:v 2 $T/v1/frames/%05d.jpg
    OMP_NUM_THREADS=4 $OP lens/board.py $T/v1 > $T/v1.log 2>&1
  fi
  OMP_NUM_THREADS=4 $OP -m lens.board2 $D/lesson.mp4 $T --out v2 > $T/v2.log 2>&1 || { echo "v2 FAILED s$s"; tail -3 $T/v2.log; }
  for v in v1 v2; do
    dir=$T/$v; [ $v = v1 ] && dir=$T/v1/board
    (cd ~/indic-doc-ocr && PYTHONPATH=. OMP_NUM_THREADS=8 $OP ~/teacher-lens/lens/board_score.py $D $dir --ocr --json $R/s${s}_$v.json > /dev/null 2>>$R/score_err.log)
  done
  echo "s$s scored"
done
echo BOARD EVAL DONE
