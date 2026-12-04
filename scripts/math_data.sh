#!/bin/bash
# Math boards (2026-11-25, after the class-9 video showed boards are mostly maths). tmux "mathdata".
cd ~/teacher-lens
G="nice -n 10 env OMP_NUM_THREADS=1 $HOME/indic-doc-ocr/.venv/bin/python -m vlm.boardsynth"
[ -d data/board_math/test ] || $G --n 200 --out data/board_math/test --test --math 0.8 --workers 8 > logs/board_math_test.log 2>&1
$HOME/indic-doc-ocr/.venv/bin/python -m vlm.export_board_test data/board_math/test board_math_test
[ -d data/board_math/train ] || $G --n 15000 --out data/board_math/train --math 0.8 --workers 8 > logs/board_math_train.log 2>&1
echo "MATH DATA DONE $(date)"
