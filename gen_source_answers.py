"""Samples K=32 answers per source image from the base model and labels them (the judge's training data).

  python gen_source_answers.py --manifest data/source_train.jsonl --out data/answers_train.jsonl
  python gen_source_answers.py --manifest data/source_dev.jsonl   --out data/answers_dev.jsonl
Use --shard i --n-shards N (with different --out files, then cat them) to split across GPUs. Resumable.
"""
import argparse
import json
import os

import torch

from common import (MAX_NEW_TOKENS, MODEL, PROMPT, chat_inputs, extract_final_answer, grade_lenient, load_image, load_qwen,
                    read_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    model, processor = load_qwen(a.model, a.device)
    model.eval()
    done = {r["id"] for r in read_jsonl(a.out)} if os.path.exists(a.out) else set()
    with open(a.out, "a") as f:
        for rec in read_jsonl(a.manifest)[a.shard::a.n_shards]:
            if rec["id"] in done:
                continue
            inputs = chat_inputs(processor, load_image(rec["image_path"]), PROMPT).to(a.device)
            with torch.no_grad():
                # repetition_penalty is left at the model's generation_config value
                out = model.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                     num_return_sequences=a.k, max_new_tokens=MAX_NEW_TOKENS)
            texts = processor.tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            answers = [extract_final_answer(t) for t in texts]
            f.write(json.dumps({**rec, "answers": answers, "correct": [grade_lenient(x, rec["name"]) for x in answers]}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
