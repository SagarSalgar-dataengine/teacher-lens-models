#!/bin/bash
# General board data for v3 (2026-11-25): real Wikipedia formulas (math, physics, chemistry) + template math + text
# in hi/mr/en. Starts after the math boards and the formula collection are done. tmux "contentdata".
cd ~/teacher-lens
until grep -q "MATH DATA DONE" logs/math_data.log 2>/dev/null; do sleep 60; done
until grep -q "^DONE" logs/content.log 2>/dev/null; do sleep 60; done
G="nice -n 10 env OMP_NUM_THREADS=1 $HOME/indic-doc-ocr/.venv/bin/python -m vlm.boardsynth"
[ -d data/board_content/test ] || $G --n 300 --out data/board_content/test --test --content 0.55 --math 0.1 --workers 8 > logs/board_content_test.log 2>&1
$HOME/indic-doc-ocr/.venv/bin/python -m vlm.export_board_test data/board_content/test board_content_test
[ -d data/board_content/train ] || $G --n 20000 --out data/board_content/train --content 0.55 --math 0.1 --workers 8 > logs/board_content_train.log 2>&1
echo "CONTENT DATA DONE $(date)"
