"""Trains the judge (LoRA on Qwen2.5-VL-7B) on labelled source answers. No target data is used.

Per image: the distinct sampled answers plus one synthetic generic negative (at most 8), class-balanced BCE on the
judge score + within-image pairwise ranking loss. The checkpoint with the best source-dev (top-1 - majority) is kept.

  2 GPUs:   torchrun --nproc_per_node 2 train_judge.py --q-per-step 4
  1 GPU:    python train_judge.py --q-per-step 8
"""
import argparse
import json
import os
import random
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from common import LORA_TARGET_REGEX, MODEL, canonical_key, grade_lenient, load_image, load_qwen, read_jsonl
from judge import Judge

GENERIC = ["yes", "no", "0", "1", "2", "unanswerable"]


def candidates(rec, rng, synth=True):
    """[(answer, correct, count)] for the distinct answers of one image."""
    keys = [canonical_key(x or "") for x in rec["answers"]]
    cnt = Counter(keys)
    rep, cor = {}, {}
    for x, k, c in zip(rec["answers"], keys, rec["correct"]):
        if k and k not in rep and (x or "").strip():
            rep[k], cor[k] = x.strip(), bool(c)
    cands = [(rep[k], cor[k], cnt[k]) for k in rep]
    if synth:
        extra = [rep[max(rep, key=lambda k: cnt[k])].split()[0]] if rep else []
        pool = [g for g in GENERIC + extra if canonical_key(g) not in rep]
        if pool:
            g = rng.choice(pool)
            cands.append((g, grade_lenient(g, rec["name"]), 0))
    return cands


def loss_fn(s, y, lambda_rank):
    npos, nneg = y.sum().clamp(min=1), (1 - y).sum().clamp(min=1)
    w = torch.where(y > 0, 0.5 / npos, 0.5 / nneg)
    bce = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * w).sum()
    pair = (y[None, :] < 0.5) & (y[:, None] > 0.5)  # [right, wrong]
    rank = F.softplus(s[None, :] - s[:, None])[pair].mean() if pair.any() else s.sum() * 0
    return bce + lambda_rank * rank


@torch.no_grad()
def evaluate(model, judge, dev, rank, world):
    model.eval()
    rows = []
    for rec in dev[rank::world]:
        c = candidates(rec, random.Random(0), synth=False)
        if not c:
            continue
        s = judge.scores_chunked(load_image(rec["image_path"], resize=False), [x[0] for x in c]).cpu().numpy()
        ok, cnt = np.array([x[1] for x in c]), np.array([x[2] for x in c])
        rows.append((float(ok[int(np.argmax(s))]), float(ok[int(np.argmax(cnt))])))
    if world > 1:
        import torch.distributed as dist
        parts = [None] * world
        dist.all_gather_object(parts, rows)
        rows = sum(parts, [])
    model.train()
    r = np.array(rows)
    return {"n": len(r), "top1": float(r[:, 0].mean()), "majority": float(r[:, 1].mean()),
            "top1_minus_maj": float((r[:, 0] - r[:, 1]).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/answers_train.jsonl")
    ap.add_argument("--dev", default="data/answers_dev.jsonl")
    ap.add_argument("--out", default="checkpoints/judge")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--q-per-step", type=int, default=4, help="images per optimizer step per process")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-cands", type=int, default=8)
    ap.add_argument("--lambda-rank", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--n-dev", type=int, default=1000)
    ap.add_argument("--token-budget", type=int, default=3000, help="memory only: max answers x image tokens per forward")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rank, world = 0, 1
    if "LOCAL_RANK" in os.environ:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
    device = a.device or f"cuda:{torch.cuda.current_device()}"
    rng = random.Random(a.seed + rank)

    from peft import LoraConfig, get_peft_model
    model, processor = load_qwen(a.model, device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                             target_modules=LORA_TARGET_REGEX))
    model.train()
    judge = Judge(model, processor)

    train = sorted(read_jsonl(a.train), key=lambda r: r["id"])
    dev = sorted(read_jsonl(a.dev), key=lambda r: r["id"])
    random.Random(0).shuffle(dev)
    dev = dev[:a.n_dev]
    order = list(train)
    random.Random(a.seed).shuffle(order)  # one epoch
    steps = len(order) // (a.q_per_step * world)
    if a.max_steps:
        steps = min(steps, a.max_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps))
    best, t0 = -9.0, time.time()
    for step in range(1, steps + 1):
        opt.zero_grad()
        total = 0.0
        for j in range(a.q_per_step):
            rec = order[((step - 1) * world + rank) * a.q_per_step + j]
            c = candidates(rec, rng)
            if not c:
                continue
            if len(c) > a.max_cands:
                pos, neg = [x for x in c if x[1]], [x for x in c if not x[1]]
                rng.shuffle(neg)
                c = (pos[:a.max_cands // 2] + neg)[:a.max_cands]
            y = torch.tensor([float(x[1]) for x in c], device=device)
            image, answers = load_image(rec["image_path"], resize=False), [x[0] for x in c]
            chunk = max(1, a.token_budget // ((image.width // 28 + 1) * (image.height // 28 + 1)))
            if len(answers) <= chunk:
                loss = loss_fn(judge.scores(image, answers), y, a.lambda_rank) / a.q_per_step
                loss.backward()
            else:  # large image: get dL/ds without gradients, then backpropagate chunk by chunk through the chain rule
                with torch.no_grad():
                    s0 = judge.scores_chunked(image, answers, chunk).float()
                s0.requires_grad_(True)
                loss = loss_fn(s0, y, a.lambda_rank) / a.q_per_step
                loss.backward()
                for c0 in range(0, len(answers), chunk):
                    (judge.scores(image, answers[c0:c0 + chunk]).float() * s0.grad[c0:c0 + chunk]).sum().backward()
            total += float(loss)
        if world > 1:  # average LoRA gradients by hand (no DDP wrapper)
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            flat = torch.cat([p.grad.flatten() for p in params])
            dist.all_reduce(flat)
            flat /= world
            offset = 0
            for p in params:
                p.grad.copy_(flat[offset:offset + p.numel()].view_as(p))
                offset += p.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if rank == 0 and step % 25 == 0:
            print(f"step {step}/{steps} loss {total:.4f} ({(time.time() - t0) / step:.2f}s/step)", flush=True)
        if step % a.eval_every == 0 or step == steps:
            res = evaluate(model, judge, dev, rank, world)
            if rank == 0:
                print(f"dev step {step}: {res}", flush=True)
                with open(os.path.join(a.out, "train_log.jsonl"), "a") as f:
                    f.write(json.dumps({"step": step, **res}) + "\n")
                if res["top1_minus_maj"] > best:
                    best = res["top1_minus_maj"]
                    model.save_pretrained(os.path.join(a.out, "best"))
            if world > 1:
                dist.barrier()


if __name__ == "__main__":
    main()
