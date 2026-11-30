"""Test-time RL (GRPO) on 500 unlabeled target images.

  --reward judge : softmax over the distinct answers of [judge score + w * log(vote share)]   (ours)
  --reward ttrv  : exact-string vote share minus 0.75 * normalized entropy                   (consensus baseline)

  python adapt.py --data data/imageneta_adapt.json --reward judge --judge checkpoints/judge/best --out runs/imageneta_judge
  python adapt.py --data data/imageneta_adapt.json --reward ttrv --out runs/imageneta_ttrv
Only "image_path" and "id" are read from the data file: no labels are used.
"""
import argparse
import json
import math
import os
import random
from collections import Counter

import torch
import torch.nn.functional as F

from common import (LORA_TARGET_REGEX, MAX_NEW_TOKENS, MODEL, PROMPT, canonical_key, chat_inputs,
                    lenient_extract_final_answer, load_image, load_qwen, read_json, stop_token_ids, truncate_at_stop)
from judge import Judge


# ----------------------------------------------------------------- rewards
def ttrv_rewards(answers):
    answers = [x.strip() for x in answers]
    k, counts = len(answers), Counter(answers)
    entropy = -sum((c / k) * math.log(c / k) for c in counts.values())
    norm_entropy = entropy / math.log(len(counts)) if k > 1 and len(counts) > 1 else 0.0
    return torch.tensor([counts[x] / k - 0.75 * norm_entropy for x in answers], dtype=torch.float32)


def judge_rewards(answers, score_fn, w):
    """score_fn(list of distinct answers) -> list of judge scores. Blank answers get reward 0."""
    keys = [canonical_key(x) for x in answers]
    rep = {}
    for x, key in zip(answers, keys):
        if key not in rep and (x or "").strip():
            rep[key] = x.strip()
    if not rep:
        return torch.zeros(len(answers), dtype=torch.float32)
    counts, distinct = Counter(keys), list(rep)
    scores = score_fn([rep[key] for key in distinct])
    z = torch.tensor([s + w * math.log(counts[key] / len(answers)) for s, key in zip(scores, distinct)])
    prob = dict(zip(distinct, torch.softmax(z, 0).tolist()))
    return torch.tensor([prob.get(key, 0.0) for key in keys], dtype=torch.float32)


# ----------------------------------------------------------------- sampling and log-probabilities
@torch.no_grad()
def sample(model, processor, inputs, k):
    out = model.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                         num_return_sequences=k, max_new_tokens=MAX_NEW_TOKENS)
    gen = out[:, inputs.input_ids.shape[1]:]
    stops = stop_token_ids(model, processor.tokenizer)
    return ([truncate_at_stop(row.tolist(), stops) for row in gen],
            processor.tokenizer.batch_decode(gen, skip_special_tokens=True))


@torch.no_grad()
def position_ids(model, inputs, length, batch):
    """Qwen2.5-VL 3D rotary positions for right-padded [prompt + response] rows, matching what generate() uses."""
    core = (model.get_base_model() if hasattr(model, "get_base_model") else model).model
    pos, _ = core.get_rope_index(inputs.input_ids[:1], mm_token_type_ids=inputs["mm_token_type_ids"][:1],
                                 image_grid_thw=inputs.image_grid_thw, attention_mask=inputs.attention_mask[:1])
    prompt_len = inputs.input_ids.shape[1]
    tail = pos[:, :, -1:] + 1 + torch.arange(length - prompt_len, device=pos.device).view(1, 1, -1)
    return torch.cat([pos, tail], dim=-1).expand(3, batch, length).contiguous()


def logprobs(model, inputs, responses, max_len):
    """Summed log-probability of each response (one forward with gradients, shared image)."""
    prompt, dev = inputs.input_ids[0].tolist(), inputs.input_ids.device
    pad = 0
    ids = torch.full((len(responses), len(prompt) + max_len), pad, dtype=torch.long, device=dev)
    for r, resp in enumerate(responses):
        ids[r, :len(prompt) + len(resp)] = torch.tensor(prompt + resp, device=dev)
    n = len(responses)
    out = model(input_ids=ids, pixel_values=inputs.pixel_values.to(model.dtype).repeat(n, 1),
                image_grid_thw=inputs.image_grid_thw.repeat(n, 1), position_ids=position_ids(model, inputs, ids.shape[1], n),
                use_cache=False, logits_to_keep=max_len + 1)
    lp = F.log_softmax(out.logits[:, :max_len].float(), dim=-1)
    return torch.stack([lp[r, :len(resp)].gather(1, torch.tensor(resp, device=dev)[:, None]).sum()
                        for r, resp in enumerate(responses)])


# ----------------------------------------------------------------- training
def build_schedule(pool, n_adapt, n_epochs, per_step, seed):
    """The same seed gives every reward the same images in the same order."""
    subset = random.Random(seed).sample(pool, min(n_adapt, len(pool)))
    schedule = []
    for epoch in range(n_epochs):
        order = list(range(len(subset)))
        random.Random(seed * 100003 + epoch).shuffle(order)
        schedule += [[subset[i] for i in order[s:s + per_step]] for s in range(0, len(order), per_step)]
    return schedule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward", choices=["judge", "ttrv"], required=True)
    ap.add_argument("--judge", help="judge LoRA directory (required for --reward judge)")
    ap.add_argument("--vote-weight", type=float, default=1.0, help="w in judge score + w * log(vote share)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k", type=int, default=32, help="responses sampled per image (reward statistics)")
    ap.add_argument("--k-train", type=int, default=16, help="of which this many receive gradients")
    ap.add_argument("--n-adapt", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--images-per-step", type=int, default=8)
    ap.add_argument("--microbatch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.reward != "judge" or a.judge, "--reward judge needs --judge"
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    from peft import LoraConfig, get_peft_model
    model, processor = load_qwen(a.model, a.device)
    policy = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                                              target_modules=LORA_TARGET_REGEX))
    params = [p for p in policy.parameters() if p.requires_grad]
    judge = None
    if a.reward == "judge":
        # The frozen judge is a second adapter on the same base weights, switched on only for scoring.
        policy.load_adapter(a.judge, adapter_name="judge", is_trainable=False)
        policy.set_adapter("default")
        assert sum(p.numel() for p in policy.parameters() if p.requires_grad) == sum(p.numel() for p in params)
        judge = Judge(policy, processor)
    opt = torch.optim.AdamW(params, lr=a.lr)

    schedule = build_schedule(read_json(a.data), a.n_adapt, a.epochs, a.images_per_step, a.seed)
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    for step, batch in enumerate(schedule, 1):
        opt.zero_grad()
        rewards_seen = []
        for rec in batch:
            image = load_image(rec["image_path"])
            inputs = chat_inputs(processor, image, PROMPT).to(a.device)
            policy.eval()
            responses, texts = sample(policy, processor, inputs, a.k)
            answers = [lenient_extract_final_answer(t) for t in texts]

            if a.reward == "ttrv":
                reward = ttrv_rewards(answers)
            else:
                def score(distinct):
                    policy.set_adapter("judge")
                    try:
                        with torch.no_grad():
                            return judge.scores_chunked(image, distinct).float().cpu().tolist()
                    finally:
                        policy.set_adapter("default")
                        torch.cuda.empty_cache()
                reward = judge_rewards(answers, score, a.vote_weight)
            reward = reward.to(a.device)
            rewards_seen.append(float(reward.mean()))

            # group-standardized advantage; a constant reward gives no update
            if len(texts) > 1 and float(reward.std()) > 1e-6:
                adv = (reward - reward.mean()) / (reward.std() + 1e-6)
            else:
                adv = torch.zeros_like(reward)

            policy.train()
            chosen = sorted(random.sample(range(a.k), min(a.k_train, a.k)))
            max_len = max(len(r) for r in responses)
            for s in range(0, len(chosen), a.microbatch):
                idx = chosen[s:s + a.microbatch]
                lp = logprobs(policy, inputs, [responses[i] for i in idx], max_len)
                (-(adv[idx] * lp).sum() / (len(chosen) * a.images_per_step)).backward()
            torch.cuda.empty_cache()

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        print(f"step {step}/{len(schedule)} mean reward {sum(rewards_seen) / len(rewards_seen):.3f}", flush=True)
        if step == len(schedule):
            policy.save_pretrained(os.path.join(a.out, "lora"), selected_adapters=["default"])


if __name__ == "__main__":
    main()
