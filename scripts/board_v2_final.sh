#!/bin/bash
# tracker v2 after the same-pixel light check: synthetic lessons again, then class-9 again (tracker, OCR, VLM with loop guard)
cd ~/teacher-lens
log() { echo "- $(date "+%d %b %H:%M") $*" | tee -a $HOME/teacher-lens/runs/BOARD_V2_LOG.md; }
log "final check start (same-pixel light check, VLM loop guard)"
rm -rf runs/board_eval/s*/v2 runs/board_eval/s*_v2.json
bash scripts/board_eval.sh > logs/board_eval.log 2>&1
~/indic-doc-ocr/.venv/bin/python lens/board_table.py | tee -a runs/BOARD_V2_LOG.md
mv runs/lesson_class9_v2/board runs/lesson_class9_v2/board_try1
mv runs/lesson_class9_v2/dashboard_next runs/lesson_class9_v2/dashboard_try1
bash scripts/lesson_v2.sh
cd ~/indic-doc-ocr && PYTHONPATH=. .venv/bin/python ~/teacher-lens/lens/agree.py --lesson ~/teacher-lens/runs/lesson_class9_v2 --vlm ft_v3h --ocr_file ocr_ours_rec_v37o.json | head -n 8 | tee -a ~/teacher-lens/runs/BOARD_V2_LOG.md
cd ~/teacher-lens && python3 -c "
import json; r=json.load(open(\"runs/lesson_class9_v2/board/vlm_ft_v3h.json\")); print(\"loops:\", [(x[\"file\"], x[\"loop\"]) for x in r if x.get(\"loop\")])" | tee -a runs/BOARD_V2_LOG.md
log "BOARD V2 FINAL DONE"
