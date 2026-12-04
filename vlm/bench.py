"""Zero-shot reading test for open VLMs on our real test sets (the same images our OCR is scored on).

  python -m vlm.bench --model Qwen/Qwen3.5-2B --tag q35_2b [--quant 4bit|bf16] [--only set1,set2]

Writes runs/pred_<tag>/<set>.json = {"idx": [...], "hyp": [...], "s_per_image": x}.
Scoring is separate (vlm/score.py, in the OCR project's venv) so every engine uses one scorer.
The sample of each set is fixed (seed 0) so every model and our OCR see exactly the same images.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
EV = Path.home() / "indic-doc-ocr/data/eval"
TLEV = ROOT / "data/eval"  # Teacher Lens test sets (board_test), same folder format
# set -> number of images in the sample (line sets are fast, page/block sets are slow)
SETS = {"him_handwriting": 150, "iiit_hw_test": 150, "marathi_hw_test": 150, "mozhi_test_hi": 150,
        "mozhi_test_mr": 150, "wikisource_hi": 150, "wikisource_mr": 150, "booklines_test": 150,
        "stress_real": 150, "him_words": 100, "sarvam_deva": 100, "sarvam_en": 60, "him_pages": 40, "him_ivb": 40, "board_test": 300,
        "board_math_test": 200, "board_content_test": 300,
        # v2 (2026-11-26): occlusion decided on real chalk pixels; maths / formula images identical to v1, answers fixed
        "board_text_test_v2": 300, "board_math_test_v2": 200, "board_content_test_v2": 300,
        # v5 (2026-12-01): boards laid out as teachers use them (vlm.boardlayout, test fonts); empty boards scored by lens/empty_score.py
        "board_layout_test": 400, "board_empty_test": 80}
PROMPT = {
    "line": "Read the text in this image. It may be Hindi, Marathi or English, printed or handwritten. "
            "Reply with only the exact text, nothing else.",
    "block": "Transcribe all the text in this image exactly as written, in reading order. The text may be Hindi, "
             "Marathi or English. Reply with only the text, nothing else.",
}
# hint mode: the VLM also gets our OCR's reading (whitespace collapsed, as our test predictions are) to check and correct
HINT = ("\n\nAn OCR engine read this image as:\n<ocr>\n{hint}\n</ocr>\nIt is often right but can have mistakes, "
        "missing or extra words. Check it against the image and reply with only the correct text.")
MAX_NEW = {"line": 64, "block": 1600}


def user_text(kind, hint=None):
    return PROMPT[kind] + ("" if hint is None else HINT.format(hint=" ".join(str(hint).split())))
# modules kept in 16-bit when the language model is loaded in 4-bit: quantising the vision side hurts reading
KEEP_16 = ["visual", "vision_tower", "vision_model", "embed_vision", "multi_modal_projector", "merger",
           "audio_tower", "embed_audio", "lm_head"]


def sample(name, n):
    d = TLEV / name if (TLEV / name).exists() else EV / name
    gt = json.loads((d / "gt.json").read_text(encoding="utf-8"))
    paths = sorted(p for p in (d / "images").iterdir() if p.suffix in (".png", ".jpg"))
    kind = json.loads((d / "meta.json").read_text()).get("kind", "line") if (d / "meta.json").exists() else "line"
    idx = list(range(len(paths)))
    random.Random(0).shuffle(idx)
    idx = sorted(idx[:n])
    return [paths[i] for i in idx], idx, kind


def prep(path, kind):
    return prep_img(Image.open(path).convert("RGB"), kind)


def prep_img(im, kind):
    """model-independent sizing (also used in training): tiny word crops are enlarged, pages are capped (10 GB GPU)"""
    w, h = im.size
    if kind == "line":
        s = max(1.0, 64 / h)
        s = min(s, 1600 / w) if w * s > 1600 else s
    else:
        s = min(1.0, 1600 / max(w, h), (1.6e6 / (w * h)) ** 0.5)
    if abs(s - 1) > 1e-3:
        im = im.resize((max(8, round(w * s)), max(8, round(h * s))), Image.BICUBIC)
    return im


def load(model_id, quant, adapter=None, loader="hf"):
    if quant == "pre":  # pre-quantised (unsloth bnb-4bit) repos only load correctly through unsloth
        loader = "unsloth"
    if adapter or loader == "unsloth":  # fine-tuned (or its base, loaded the same way for a fair comparison)
        from unsloth import FastVisionModel
        model, proc = FastVisionModel.from_pretrained(adapter or model_id, load_in_4bit=quant != "bf16")
        FastVisionModel.for_inference(model)
        proc.tokenizer.padding_side = "left"
        return model, proc
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    kw = dict(dtype=torch.bfloat16, device_map="cuda:0")
    if quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, llm_int8_skip_modules=KEEP_16)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    return model, proc


def generate(model, proc, images, kind, hints=None):
    hints = hints or [None] * len(images)
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_text(kind, h)}]}]
            for im, h in zip(images, hints)]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt", padding=True, enable_thinking=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW[kind], do_sample=False)
    return [t.strip() for t in proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "bf16", "pre"],
                    help="pre = the repo is already quantised (e.g. unsloth bnb-4bit), load as it is")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0, help="quick check: first N images of each set")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--block_batch", type=int, default=4)
    ap.add_argument("--adapter", default=None, help="LoRA folder from vlm.train")
    ap.add_argument("--loader", default="hf", choices=["hf", "unsloth"])
    ap.add_argument("--hint", action="store_true", help="give the VLM our OCR's reading of each image")
    ap.add_argument("--hint_from", default="base", help="which OCR's readings: runs/suite_<tag>_<set> / ours_<tag>_<set>")
    args = ap.parse_args()
    model, proc = load(args.model, args.quant, args.adapter, args.loader)
    out = ROOT / f"runs/pred_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    print("loaded", args.model, args.quant, f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    for name, n in SETS.items():
        if args.only and name not in args.only.split(","):
            continue
        f = out / f"{name}.json"
        if f.exists() and not args.limit:
            continue
        paths, idx, kind = sample(name, n)
        if args.limit:
            paths, idx = paths[:args.limit], idx[:args.limit]
        hint_all = None
        if args.hint:  # our OCR's predictions on the same images (from the OCR test suite)
            hf = Path.home() / f"indic-doc-ocr/runs/suite_{args.hint_from}_{name}.json"
            alt = ROOT / (f"runs/ours_{name}.json" if args.hint_from == "base" else f"runs/ours_{args.hint_from}_{name}.json")
            hf = hf if hf.exists() else alt
            if not hf.exists():
                print(name, "no OCR predictions for hints: skipped", flush=True)
                continue
            hint_all = json.loads(hf.read_text(encoding="utf-8"))
        bs = args.batch if kind == "line" else args.block_batch
        hyps, t0, shrunk = [], time.time(), 0
        for i in range(0, len(paths), bs):
            ims = [prep(p, kind) for p in paths[i:i + bs]]
            hs = [hint_all[j] for j in idx[i:i + bs]] if hint_all else None
            try:
                hyps += generate(model, proc, ims, kind, hs)
            except torch.cuda.OutOfMemoryError:  # too much for one batch: same images one by one
                torch.cuda.empty_cache()
                for k, im in enumerate(ims):
                    h1 = [hs[k]] if hs else None
                    try:
                        hyps += generate(model, proc, [im], kind, h1)
                    except torch.cuda.OutOfMemoryError:  # last resort, counted in the output
                        torch.cuda.empty_cache()
                        im.thumbnail((1100, 1100))
                        hyps += generate(model, proc, [im], kind, h1)
                        shrunk += 1
        dt = (time.time() - t0) / max(1, len(paths))
        f.write_text(json.dumps({"idx": idx, "hyp": hyps, "s_per_image": round(dt, 3), "kind": kind,
                                 "model": args.model, "quant": args.quant,
                                 "adapter": args.adapter, "hint": args.hint and args.hint_from, "shrunk_for_memory": shrunk}, ensure_ascii=False), encoding="utf-8")
        print(name, len(hyps), f"{dt:.2f}s/img", "|", " || ".join(hyps[:3])[:200], flush=True)
    print("peak GPU", f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
