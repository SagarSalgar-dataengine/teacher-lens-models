"""LoRA fine-tuning of a VLM for reading classroom boards, handwriting and printed pages (Hindi / Marathi / English).

  python -m vlm.train --model Qwen/Qwen3.5-2B --quant bf16 --mix configs/ft_mix_v1.json --out runs/ft_q35_2b_v1
  python -m vlm.train ... --dry      only print two rendered training examples (checks the chat format) and stop

Data: openly licensed or our own synthetic sources only (see the mix file). No test set is ever read.
The prompts and image sizing are exactly the ones the test (vlm.bench) uses.
"""
import argparse
import glob
import io
import json
import random
from pathlib import Path

from unsloth import FastVisionModel  # noqa: I001  (must be imported before transformers)
from unsloth.trainer import UnslothVisionDataCollator
import pyarrow.parquet as pq
import torch
from PIL import Image
from trl import SFTConfig, SFTTrainer

from vlm.bench import prep_img, user_text

ROOT = Path(__file__).resolve().parent.parent
# chat markers: everything up to and including the answer marker is NOT trained on (only the answer is)
MARKERS = {"qwen3_5": ("<|im_start|>user\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
           "qwen3_vl": ("<|im_start|>user\n", "<|im_start|>assistant\n"),
           "gemma4": ("<|turn>user\n", "<|turn>model\n")}


def page_text(ann):
    """synthetic document page -> its lines in the generator's reading order"""
    return "\n".join(ln["text"] for ln in json.loads(ann)["lines"] if ln["text"].strip())


def load_source(src):
    """-> list of (image bytes, text, kind)"""
    rows = []
    for d in src["paths"]:
        base = Path(d).expanduser()
        base = base if base.is_absolute() else ROOT / base
        for f in sorted(glob.glob(str(base / "*.parquet"))):
            t = pq.read_table(f).to_pydict()
            img = t.get("jpg") or t.get("png") or t.get("img")
            if "ann" in t:
                txt = [page_text(a) for a in t["ann"]]
            else:
                txt = t["text"]
            hints = t.get("hint") or [None] * len(txt)  # hinted sources (vlm/hints.py): our OCR's reading
            keep = (lambda x: x is not None) if src.get("allow_empty") else (lambda x: x and x.strip())
            rows += [(b, x, src["kind"], h) for b, x, h in zip(img, txt, hints) if keep(x)]  # allow_empty: empty board -> ""
            if src.get("limit") and len(rows) >= src["limit"]:
                return rows[:src["limit"]]
    return rows


class Mix(torch.utils.data.Dataset):
    def __init__(self, mix, n, seed=0):
        self.src = [(s, load_source(s)) for s in mix["sources"]]
        for s, rows in self.src:
            print(f"source {s['name']}: {len(rows)} examples, weight {s['weight']}", flush=True)
            if not rows:
                raise SystemExit(f"source {s['name']} is empty: stop before training on a wrong mix")
        rng = random.Random(seed)
        w = [s["weight"] for s, _ in self.src]
        self.order = [(k, rng.randrange(len(self.src[k][1]))) for k in rng.choices(range(len(self.src)), w, k=n)]

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        k, j = self.order[i]
        b, text, kind, hint = self.src[k][1][j]
        im = prep_img(Image.open(io.BytesIO(b)).convert("RGB"), kind)
        return {"messages": [
            {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": user_text(kind, hint)}]},
            {"role": "assistant", "content": [{"type": "text", "text": text}]}]}


class Lazy:
    """The trainer accepts only a datasets.Dataset or a plain list. The list holds sample numbers; images are decoded
    here, inside the data-loader workers, so the full mix is never held in memory."""

    def __init__(self, ds, collator):
        self.ds, self.collator = ds, collator

    def __call__(self, idx):
        return self.collator([self.ds[x["idx"]] for x in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", default="4bit", choices=["4bit", "bf16"])
    ap.add_argument("--mix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=3072)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--resume", default="", help="checkpoint folder to continue from (same --out, same settings)")
    a = ap.parse_args()
    mix = json.loads((ROOT / a.mix).read_text())
    model, proc = FastVisionModel.from_pretrained(a.model, load_in_4bit=a.quant == "4bit",
                                                  use_gradient_checkpointing="unsloth")
    model = FastVisionModel.get_peft_model(model, r=a.r, lora_alpha=a.r, lora_dropout=0.0,
                                           finetune_vision_layers=True, finetune_language_layers=True,
                                           finetune_attention_modules=True, finetune_mlp_modules=True)
    ds = Mix(mix, a.steps * a.batch * a.accum if not a.dry else 16)
    mt = model.config.model_type
    if mt not in MARKERS:
        raise SystemExit(f"no chat markers known for {mt}: add them (checked with --dry) before training")
    collator = UnslothVisionDataCollator(model, proc, resize="max", max_seq_length=a.max_len,
                                         train_on_responses_only=True, instruction_part=MARKERS[mt][0],
                                         response_part=MARKERS[mt][1])
    FastVisionModel.for_training(model)
    cfg = SFTConfig(output_dir=str(ROOT / a.out), per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.accum,
                    max_steps=2 if a.dry else a.steps, learning_rate=a.lr, lr_scheduler_type="cosine",
                    warmup_steps=0 if a.dry else 100, logging_steps=1 if a.dry else 20, save_steps=10**9 if a.dry else 500, save_total_limit=None, optim="adamw_8bit", weight_decay=0.0,
                    bf16=True, seed=3407, report_to="none", remove_unused_columns=False, dataset_text_field="",
                    dataset_kwargs={"skip_prepare_dataset": True}, max_length=a.max_len, dataloader_num_workers=4)
    trainer = SFTTrainer(model=model, processing_class=proc.tokenizer, data_collator=Lazy(ds, collator),
                         train_dataset=[{"idx": i} for i in range(len(ds))], args=cfg)
    if a.dry:  # the real trainer, data loader and training loop for 2 steps: exactly what the long run will do
        r = trainer.train()
        print(f"=== TRAINER OK: 2 steps, loss {r.training_loss:.3f}, "
              f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        b = collator([ds[0], ds[1]])
        for i in range(2):
            ids = b["input_ids"][i]
            lab = b["labels"][i]
            txt = proc.tokenizer.decode(ids[ids != proc.tokenizer.pad_token_id])
            print("=== INPUT (image tokens removed) ===\n", txt.replace("<|image_pad|>", "")[-700:])
            print("=== TRAINED ON ===\n", repr(proc.tokenizer.decode(lab[lab != -100])))
        return
    trainer.train(resume_from_checkpoint=str(ROOT / a.resume) if a.resume else None)
    model.save_pretrained(str(ROOT / a.out / "final"))
    proc.save_pretrained(str(ROOT / a.out / "final"))
    (ROOT / a.out / "train_args.json").write_text(json.dumps(vars(a), indent=1))
    print("DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
