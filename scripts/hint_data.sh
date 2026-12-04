#!/bin/bash
# Fresh data our OCR never trained on (new seeds) + our OCR's reading of it as hints. CPU only, threads capped
# so the GPU jobs are not starved. Runs in tmux "hintdata". Done marker: logs/hint_data.done
cd ~/indic-doc-ocr
export PYTHONPATH=. OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PY=.venv/bin/python
TL=~/teacher-lens
# OpenCV capped to 1 thread per process; the module is imported (not run as __main__) so its workers can start
gen() { $PY -c "import cv2,importlib,sys; cv2.setNumThreads(1); m=importlib.import_module(sys.argv[1]); sys.argv=sys.argv[1:]; m.main()" "$@"; }
[ -d $TL/data/fresh/pages ] || gen ocr.docsynth --n 6000 --out $TL/data/fresh/pages --workers 6 --seed 4242 > $TL/logs/fresh_pages.log 2>&1
[ -d $TL/data/fresh/hand_hi ] || gen ocr.handsynth --n 15000 --out $TL/data/fresh/hand_hi --workers 6 --seed 7 > $TL/logs/fresh_hand_hi.log 2>&1
[ -d $TL/data/fresh/hand_en ] || gen ocr.handsynth --n 10000 --latin --out $TL/data/fresh/hand_en --workers 6 --seed 8 > $TL/logs/fresh_hand_en.log 2>&1
until grep -q "^DONE" $TL/logs/board_train.log 2>/dev/null; do sleep 60; done
hint() {  # SRC KIND OUT LIMIT PROCS
  for k in $(seq 0 $(( $5 - 1 ))); do
    $PY $TL/vlm/hints.py --src $1 --kind $2 --out $3 --limit $4 --part $k --parts $5 --threads 2 > $TL/logs/hints_$(basename $3)_$k.log 2>&1 &
  done
  wait
}
hint $TL/data/fresh/hand_hi line $TL/data/hinted/hand_hi 15000 2
hint $TL/data/fresh/hand_en line $TL/data/hinted/hand_en 10000 2
hint $TL/data/board/train block $TL/data/hinted/board 12000 5
hint $TL/data/fresh/pages block $TL/data/hinted/pages 6000 5
touch $TL/logs/hint_data.done
echo "HINT DATA DONE $(date)"
