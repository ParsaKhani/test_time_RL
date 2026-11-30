"""Greedy evaluation (one answer per image, 48 tokens).

  python evaluate.py --data data/imageneta_eval.json --out results/imageneta_base.jsonl
  python evaluate.py --data data/imageneta_eval.json --lora runs/imageneta_judge/lora --out results/imageneta_judge.jsonl
"""
import argparse
import json
import os

import torch

from common import (MAX_NEW_TOKENS, MODEL, PROMPT, chat_inputs, extract_final_answer, grade_record, load_image,
                    load_qwen, read_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", help="adapted LoRA directory; omit for the base model")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    model, processor = load_qwen(a.model, a.device)
    if a.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.lora)
    model.eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    records, n_correct = read_json(a.data), 0
    with open(a.out, "w") as f:
        for rec in records:
            inputs = chat_inputs(processor, load_image(rec["image_path"]), PROMPT).to(a.device)
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS, repetition_penalty=1.0,
                                     temperature=None, top_p=None, top_k=None)
            text = processor.tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            answer = extract_final_answer(text)
            correct = grade_record(answer, rec)
            n_correct += correct
            f.write(json.dumps({"id": rec["id"], "name": rec["name"], "text": text, "answer": answer, "correct": correct}) + "\n")
    n = len(records)
    print(f"n={n}  accuracy {100 * n_correct / n:.1f}%")


if __name__ == "__main__":
    main()
