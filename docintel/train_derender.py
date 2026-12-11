"""LoRA fine-tuning + evaluation of a Qwen3-VL chart derenderer (report section 5.1).

Runs on Colab (T4 / L4 / A100). Plain transformers + peft, with no TRL/Unsloth version churn.

    # zero-shot baseline
    python -m docintel.train_derender eval --model Qwen/Qwen3-VL-2B-Instruct \
        --data data/synth_charts/val.jsonl data/charts_real/real.jsonl --out results/derender/base
    # fine-tune, then evaluate the adapter
    python -m docintel.train_derender train --model Qwen/Qwen3-VL-2B-Instruct \
        --train data/synth_charts/train.jsonl --out checkpoints/derender-2b
    python -m docintel.train_derender eval --model Qwen/Qwen3-VL-2B-Instruct \
        --adapter checkpoints/derender-2b --data ... --out results/derender/lora
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

# transformers v5 kernelizes models with hub kernels by default, in inference mode, before we
# switch to training. Keep the plain torch path: reproducible, and no triton dependency.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from .derender import PROMPT, aggregate, parse_table, score_table

MAX_PIXELS = 640 * 640   # ~400 vision tokens for Qwen3-VL (32x32 px per merged token)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- data
def load_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]
    for r in rows:
        r["_image_path"] = str((Path(path).parent / r["image"]).resolve())
    return rows


def load_image(path: str, max_pixels: int = MAX_PIXELS) -> Image.Image:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        s = math.sqrt(max_pixels / (w * h))
        im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    return im


def messages(with_answer: str | None = None) -> list[dict]:
    m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    if with_answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": with_answer}]})
    return m


# ---------------------------------------------------------------- model
def pick_dtype(name: str) -> torch.dtype:
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16      # L4 / A100 / H100
        return torch.float16 if torch.cuda.is_available() else torch.float32  # T4: fp16 + GradScaler
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def load_model(model_id: str, dtype: torch.dtype, adapter: str | None = None, attn: str = "sdpa"):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(adapter or model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, attn_implementation=attn,
        device_map="cuda" if torch.cuda.is_available() else None)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model, proc


# ---------------------------------------------------------------- eval
@torch.no_grad()
def generate(model, proc, images: list[Image.Image], max_new_tokens: int = 768) -> list[str]:
    proc.tokenizer.padding_side = "left"
    text = proc.apply_chat_template(messages(), tokenize=False, add_generation_prompt=True)
    enc = proc(text=[text] * len(images), images=images, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def evaluate(model, proc, rows: list[dict], out_dir: Path, tag: str, batch_size: int = 8,
             limit: int | None = None) -> dict:
    model.eval()
    rows = rows[:limit] if limit else rows
    out_dir.mkdir(parents=True, exist_ok=True)
    recs, t0 = [], time.time()
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        texts = generate(model, proc, [load_image(r["_image_path"]) for r in chunk])
        for r, txt in zip(chunk, texts):
            tol = 0.01 if r.get("labels_printed") else 0.05
            s = score_table(parse_table(txt), r["target"], rel_tol=tol)
            recs.append({"id": r["id"], "type": r["type"], "labels_printed": r.get("labels_printed"),
                         "rel_tol": tol, **s, "raw": txt, "gold": r["target_text"]})
        print(f"[{tag}] {min(i + batch_size, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    with open(out_dir / f"{tag}_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    groups = defaultdict(list)
    for r in recs:
        groups["ALL"].append(r)
        groups[f"type={r['type']}"].append(r)
        groups[f"labels={'printed' if r['labels_printed'] else 'estimate'}"].append(r)
    summary = {k: aggregate(v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0] != "ALL", kv[0]))}
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_summary(summary: dict, tag: str) -> None:
    print(f"\n### {tag}")
    print(f"{'slice':<24}{'n':>5}{'json':>7}{'cellF1':>8}{'perfect':>9}{'x_acc':>7}")
    for k, v in summary.items():
        print(f"{k:<24}{v['n_charts']:>5}{v['json_valid']:>7.0%}{v['cell_f1']:>8.1%}"
              f"{v['perfect_charts']:>9.0%}{v['x_acc']:>7.0%}")


# ---------------------------------------------------------------- train
def encode_example(proc, row: dict) -> dict:
    """Tokenise one (image, prompt, target) example; loss only on the assistant answer."""
    img = load_image(row["_image_path"])
    full = proc.apply_chat_template(messages(row["target_text"]), tokenize=False)
    prompt = proc.apply_chat_template(messages(), tokenize=False, add_generation_prompt=True)
    enc = proc(text=[full], images=[img], return_tensors="pt")
    p_ids = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"][0]
    n_prompt = p_ids.shape[0]
    ids = enc["input_ids"]
    if not torch.equal(ids[0, :n_prompt], p_ids):
        raise RuntimeError("chat template: prompt is not a prefix of prompt+answer; masking would be wrong")
    labels = ids.clone()
    labels[:, :n_prompt] = -100
    enc["labels"] = labels
    return enc


def train(a) -> None:
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dtype = pick_dtype(a.dtype)
    print(f"dtype={dtype}  device={torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}")
    model, proc = load_model(a.model, dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS,
        # restrict to the language model: the vision tower uses different module names anyway
        exclude_modules=r".*visual.*", task_type="CAUSAL_LM"))
    for p in model.parameters():          # LoRA weights in fp32 for stable fp16/bf16 training
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    rows = load_jsonl(Path(a.train))
    if a.max_train:
        rows = rows[:a.max_train]
    steps_per_epoch = math.ceil(len(rows) / a.grad_accum)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_scaler = dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")

    model.train()
    step, t0, run_loss, n_loss, bad = 0, time.time(), 0.0, 0, 0
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(rows)
        for i, row in enumerate(rows):
            batch = {k: v.to(model.device) for k, v in encode_example(proc, row).items()}
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32 and torch.cuda.is_available()):
                loss = model(**batch).loss / a.grad_accum
            if not torch.isfinite(loss):
                bad += 1
                if bad > 20:
                    raise RuntimeError("loss keeps overflowing; rerun with --dtype fp32 (T4) or bf16 (L4/A100)")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            run_loss += loss.item() * a.grad_accum
            n_loss += 1
            if (i + 1) % a.grad_accum == 0 or i == len(rows) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % a.log_every == 0 or step == total:
                    el = time.time() - t0
                    rec = {"step": step, "total": total, "epoch": ep, "loss": round(run_loss / max(n_loss, 1), 4),
                           "lr": sched.get_last_lr()[0], "elapsed_s": round(el), "eta_s": round(el / step * (total - step))}
                    print(rec, flush=True)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    run_loss, n_loss = 0.0, 0
                if a.save_every and step % a.save_every == 0:
                    model.save_pretrained(out / f"step-{step}")
    model.save_pretrained(out)
    proc.save_pretrained(out)
    (out / "train_args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    print(f"saved adapter -> {out}")


# ---------------------------------------------------------------- cli
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    e.add_argument("--adapter", default=None)
    e.add_argument("--data", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--dtype", default="auto")
    t = sub.add_parser("train")
    t.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    t.add_argument("--train", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--max-train", type=int, default=None)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--dtype", default="auto")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--save-every", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
        return
    model, proc = load_model(a.model, pick_dtype(a.dtype), a.adapter)
    for d in a.data:
        tag = Path(d).stem
        s = evaluate(model, proc, load_jsonl(Path(d)), Path(a.out), tag, a.batch_size, a.limit)
        print_summary(s, f"{tag}  ({a.adapter or a.model})")


if __name__ == "__main__":
    main()
