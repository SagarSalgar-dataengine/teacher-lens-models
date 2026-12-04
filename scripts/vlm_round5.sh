#!/bin/bash
# VLM round 5 (ft_v5), 2026-12-01. tmux "vlm5". Log runs/FT_LOG.md (absolute paths everywhere).
# Root causes found on real boards (generic, not one lesson): (1) training boards never showed how teachers lay out
# a board (worked solutions whose lines follow from each other, side sums next to a step, numbered problems, a date,
# two columns); (2) no training board was ever empty: the generator dropped them AND vlm/train.py + vlm/hints.py
# silently dropped every example whose answer is "". Fix: vlm/boardlayout.py + allow_empty / --keep_empty.
# Recipe otherwise identical to ft_v3 (the current reader), so any change comes from the data.
cd ~/teacher-lens
PY=~/uns/bin/python
OCR=~/indic-doc-ocr
OP="$OCR/.venv/bin/python"
TL=$HOME/teacher-lens
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $TL/runs/FT_LOG.md; }
read TAG REPO QUANT < <(grep -o "fine-tune base: .*" runs/FT_LOG.md | head -1 | sed "s/fine-tune base: //; s/[()]//g")
HT=rec_v37o
HREC=export/$HT/rec_fp32.onnx
G="nice -n 10 env OMP_NUM_THREADS=1 PYTHONPATH=$OCR $OP -m vlm.boardlayout --workers 8"
log "round 5 start (base $REPO $QUANT): board layouts + empty boards"
[ -d data/board/layout_train ] || $G --n 20000 --out data/board/layout_train --extra_fonts > logs/layout_train.log 2>&1
[ -d data/board/layout_hintsrc ] || $G --n 4000 --out data/board/layout_hintsrc --extra_fonts --seed_offset 100000000 > logs/layout_hintsrc.log 2>&1
[ -d data/board/layout_test ] || $G --n 420 --out data/board/layout_test --test > logs/layout_test.log 2>&1
[ -d data/board/empty_test ] || $G --n 80 --out data/board/empty_test --test --empty_share 1.0 --seed_offset 500000000 > logs/empty_test.log 2>&1
for d in layout_train layout_hintsrc layout_test empty_test; do log "  $d: $(tail -1 logs/$d.log)"; done
$OP -m vlm.export_board_test data/board/layout_test board_layout_test nonempty > /dev/null && \
$OP -m vlm.export_board_test data/board/empty_test board_empty_test empty > /dev/null || { log "test export FAILED"; log "ROUND5 DONE"; exit 1; }
log "tests: board_layout_test $(python3 -c "import json;print(len(json.load(open('data/eval/board_layout_test/gt.json'))))"), board_empty_test $(python3 -c "import json;print(len(json.load(open('data/eval/board_empty_test/gt.json'))))")"
for p in 0 1 2 3; do
  (cd $OCR && PYTHONPATH=. nice -n 10 $OP $TL/vlm/hints.py --src $TL/data/board/layout_hintsrc --kind block --keep_empty \
     --out $TL/data/hinted/board_layout --rec $HREC --corrupt 0.35 --seed 5 --part $p --parts 4 --threads 2) > $TL/logs/hints_layout_$p.log 2>&1 &
done
wait
n=$(ls data/hinted/board_layout/*.parquet 2>/dev/null | wc -l)
[ "$n" -ge 4 ] || { log "hinted layout boards incomplete ($n parts)"; log "ROUND5 DONE"; exit 1; }
log "hinted layout boards: $n parts; $(grep -h 'hint kinds' logs/hints_layout_*.log | head -1)"
for t in board_layout_test board_empty_test; do
  (cd $OCR && PYTHONPATH=. $OP $TL/vlm/ours_on.py $t $HREC $HT) >> logs/ours_on.log 2>&1
done
log "OCR hint files for the new tests made"
python3 - <<PYEOF
import json
m = json.load(open("$TL/configs/ft_mix_v3.json"))
m["note"] = "v5 (2026-12-01): v3 + boards laid out as teachers use them (vlm.boardlayout) incl. empty / date-only boards (allow_empty)"
m["sources"] += [{"name": "board_layout", "paths": ["data/board/layout_train"], "kind": "block", "weight": 0.12, "allow_empty": True},
                 {"name": "board_layout_hint", "paths": ["data/hinted/board_layout"], "kind": "block", "weight": 0.10, "allow_empty": True}]
json.dump(m, open("$TL/configs/ft_mix_v5.json", "w"), indent=1)
PYEOF
$PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v5.json --out runs/ft_v5_dry --dry --batch 1 --accum 8 \
  > logs/ft_v5_dry.log 2>&1 && rm -rf runs/ft_v5_dry \
  || { log "ft_v5 dry check FAILED: $(grep -E 'Error|empty' logs/ft_v5_dry.log | tail -1)"; log "ROUND5 DONE"; exit 1; }
log "ft_v5 dry check ok: $(grep -o 'TRAINER OK.*' logs/ft_v5_dry.log); $(grep -h 'source board_layout' logs/ft_v5_dry.log | tr '\n' ' ')"
if $PY -m vlm.train --model $REPO --quant $QUANT --mix configs/ft_mix_v5.json --out runs/ft_v5 \
     --steps 2500 --batch 1 --accum 8 --lr 1e-4 > logs/ft_v5.log 2>&1; then
  log "trained ft_v5: $(grep -o "train_loss[^,]*" logs/ft_v5.log | tail -1)"
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v5/final --tag ft_v5h --quant $QUANT --hint --hint_from $HT > logs/bench_ft_v5h.log 2>&1 \
    && log "measured ft_v5h (hints $HT)" || log "ft_v5h measure FAILED"
  NB=iiit_hw_test,stress_real,sarvam_en,him_ivb,him_handwriting,him_words,mozhi_test_mr,wikisource_hi,him_pages,mozhi_test_hi,sarvam_deva,wikisource_mr,marathi_hw_test,booklines_test
  $PY -m vlm.bench --model $REPO --adapter runs/ft_v5/final --tag ft_v5h31 --quant $QUANT --hint --only $NB > logs/bench_ft_v5h31.log 2>&1 \
    && log "measured ft_v5h31 (v3.1 hints, non-board sets)" || log "ft_v5h31 measure FAILED"
else log "ft_v5 training FAILED: $(grep -E Error logs/ft_v5.log | tail -1)"; fi
# the current reader on the two new tests (same hints), for a like-for-like comparison
$PY -m vlm.bench --model $REPO --adapter runs/ft_v3/final --tag ft_v3h --quant $QUANT --hint --hint_from $HT --only board_layout_test,board_empty_test \
  > logs/bench_ft_v3h_r5.log 2>&1 && log "measured ft_v3h on the new tests" || log "ft_v3h new tests FAILED"
(cd $OCR && PYTHONPATH=. OMP_NUM_THREADS=4 $OP $TL/vlm/score.py --ours $HT > /dev/null 2>>$TL/logs/score.log) && log "scored: runs/VLM_BENCH.md" || log "score FAILED"
python3 lens/empty_score.py ft_v3h ft_v5h > /dev/null && log "empty boards: runs/EMPTY_BOARDS.md"
if [ -d runs/ft_v5/final ]; then
  L=$TL/runs/lesson_class9_timed
  $PY -m lens.vlm_read $L --model $REPO --quant $QUANT --tag ft_v5h --prompt block --adapter runs/ft_v5/final --hint --hint_file ocr_ours_$HT.json \
    > logs/lesson_ft_v5h.log 2>&1 && log "class-9 read by ft_v5h" || log "class-9 ft_v5h FAILED"
  for t in ft_v3h ft_v5h; do
    echo "== $t" >> runs/R5_CLASS9_MATHCHECK.md
    $OP lens/mathcheck.py $L/board/vlm_$t.json >> runs/R5_CLASS9_MATHCHECK.md 2>&1
  done
  log "class-9 maths check: $(grep -h 'consistent %' runs/R5_CLASS9_MATHCHECK.md | tr '\n' ' ')"
fi
log "ROUND5 DONE"
