"""A VLM reads each stable board state of a lesson (states lasting >= 10 s, from lens/board.py).

  python -m lens.vlm_read OUTDIR --model Qwen/Qwen3.5-2B --quant 4bit --tag q35_2b [--adapter DIR] [--prompt block] [--hint]
-> OUTDIR/board/vlm_<tag>.json [{"file", "t_from", "t_to", "text", "s"}]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from vlm.bench import load, prep_img, user_text

PROMPT = ("This is a classroom blackboard. Transcribe everything written on it, top to bottom, one written line per "
          "line. It may contain mathematics (write powers as x^2, fractions as a/b), Hindi, Marathi or English. "
          "Skip anything you cannot read; do not guess. Reply with only the transcription.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--min_s", type=float, default=10)
    ap.add_argument("--loader", choices=["hf", "unsloth"], default=None, help="default: unsloth with --adapter, else hf")
    ap.add_argument("--prompt", choices=["board", "block"], default="board",
                    help="block = the page prompt and image size the fine-tuned models were trained with")
    ap.add_argument("--hint", action="store_true", help="also give our OCR's reading (board/ocr_ours.json), block only")
    ap.add_argument("--hint_file", default="ocr_ours.json", help="which OCR reading in OUTDIR/board gives the hints")
    a = ap.parse_args()
    bd = Path(a.outdir) / "board"
    states = [s for s in json.loads((bd / "states.json").read_text())["states"] if s["t_to"] - s["t_from"] >= a.min_s]
    model, proc = load(a.model, a.quant, a.adapter, a.loader or ("unsloth" if a.adapter else "hf"))
    hints = {}
    if a.hint:
        assert a.prompt == "block", "--hint needs --prompt block (the format the hinted model was trained on)"
        hints = {h["file"]: h["text"] for h in json.loads((bd / a.hint_file).read_text(encoding="utf-8"))}
    res = []
    for s in states:
        im = Image.open(bd / s["file"]).convert("RGB")
        if a.prompt == "block":
            im, prompt = prep_img(im, "block"), user_text("block", hints[s["file"]] if a.hint else None)
        else:
            im.thumbnail((1600, 1600))
            prompt = PROMPT
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        x = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                     return_tensors="pt", enable_thinking=False).to(model.device)
        t0 = time.time()
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=600, do_sample=False)
        text = proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        loop = looping(text)
        if loop:  # a repetition loop (seen on a nearly empty board with an empty OCR hint): read once more, penalised
            with torch.inference_mode():
                y = model.generate(**x, max_new_tokens=600, do_sample=False, repetition_penalty=1.15)
            text = proc.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if looping(text):
                text = unloop(text)  # still looping: the repeats are cut, the board is flagged
            else:
                loop = "fixed by re-reading"
        res.append({**s, "text": text, "s": round(time.time() - t0, 1), "model": a.model, "adapter": a.adapter,
                    "prompt": a.prompt, "hint": a.hint and a.hint_file, **({"loop": loop} if loop else {})})
        print(f"--- {s['file']} {s['t_from']}-{s['t_to']}s\n{text}", flush=True)
    (bd / f"vlm_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def looping(text):
    """one line 3+ times in a row (what a repetition loop looks like on a board)"""
    L = [l.strip() for l in text.splitlines() if l.strip()]
    return any(L[i] == L[i + 1] == L[i + 2] for i in range(len(L) - 2))


def unloop(text):
    out = []
    for l in text.splitlines():
        if len(out) >= 2 and l.strip() and l.strip() == out[-1].strip() == out[-2].strip():
            continue
        out.append(l)
    return "\n".join(out)


if __name__ == "__main__":
    main()
