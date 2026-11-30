"""Shared pieces: model loading, image preprocessing, prompt, answer extraction and grading."""
import json
import re

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_SIDE = 1024
MAX_NEW_TOKENS = 48
LORA_TARGET_REGEX = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"

PROMPT = """Look at the image and identify the single main object or animal in it.
Give a SHORT answer (a common name, at most a few words) -- do not describe the whole scene.
End your response with a new line that reads exactly:
Final answer: <your short answer>"""

_STOPWORDS = {"a", "an", "the", "small", "large", "young", "wild", "domestic"}


# ----------------------------------------------------------------- answers and grading
def extract_final_answer(text):
    """Strict extraction (source answers and evaluation)."""
    m = re.search(r"final\s*answer\s*:\s*(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip().split("\n")[0].strip(".")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else text.strip()


def lenient_extract_final_answer(text):
    """Used for test-time RL rewards: if the response ends in a bare 'Final answer:', take the line above it."""
    ans = extract_final_answer(text)
    if ans.strip().lower().rstrip(":").strip() in ("", "final answer"):
        lines = [l.strip() for l in text.strip().split("\n") if l.strip() and "final answer" not in l.lower()]
        if lines:
            return lines[-1].strip(".").strip()
    return ans


def normalize(s):
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower().strip())
    return " ".join(w for w in s.split() if w not in _STOPWORDS)


def canonical_key(s):
    """Grouping key for votes: 'lady bug' and 'ladybug' count as the same answer."""
    return normalize(s).replace(" ", "")


def grade_strict(prediction, name):
    """Strict rule: the normalized class name is a substring of the normalized prediction (also ignoring spaces)."""
    pred, gt = normalize(prediction), normalize(name)
    if not pred or not gt:
        return False
    return gt in pred or gt.replace(" ", "") in pred.replace(" ", "")


def grade_lenient(prediction, name):
    """Head-noun rule: strict, or the last word of the class name appears as a whole word."""
    if grade_strict(prediction, name):
        return True
    pred, gt = normalize(prediction), normalize(name)
    return bool(pred and gt and re.search(rf"\b{re.escape(gt.split()[-1])}\b", pred))


def grade_record(prediction, rec):
    """Applies rec["match"] to the class name and any aliases."""
    grade = {"strict": grade_strict, "head_noun": grade_lenient}[rec["match"]]
    return any(grade(prediction, n) for n in [rec["name"]] + rec.get("aliases", []))


# ----------------------------------------------------------------- data, model, inputs
def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_image(path, resize=True):
    from PIL import Image
    image = Image.open(path).convert("RGB")
    if resize and max(image.size) > MAX_SIDE:
        s = MAX_SIDE / max(image.size)
        image = image.resize((max(1, int(image.width * s)), max(1, int(image.height * s))), Image.LANCZOS)
    return image


def load_qwen(model_path, device):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16, device_map=device)
    return model, processor


def chat_inputs(processor, image, text):
    from qwen_vl_utils import process_vision_info
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
    chat = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(msgs)
    return processor(text=[chat], images=images, padding=True, return_tensors="pt")


def stop_token_ids(model, tokenizer):
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids = set() if eos is None else set(eos if isinstance(eos, (list, tuple)) else [eos])
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return ids


def truncate_at_stop(ids, stop_ids):
    for i, t in enumerate(ids):
        if t in stop_ids:
            return ids[: i + 1]
    return ids
