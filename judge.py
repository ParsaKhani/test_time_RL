"""The learned judge: the VLM re-reads the image with a proposed answer and scores logit(yes) - logit(no)."""
import torch

from common import chat_inputs

JUDGE_PROMPT = "Question: {q}\nProposed answer: {a}\nIs the proposed answer correct? Answer yes or no."
# The recognition policy prompt has no question field, so the judge always gets this one.
QUESTION = "What is the single main object or animal in this image?"


class Judge:
    def __init__(self, model, processor):
        self.p = processor
        tok = processor.tokenizer
        self.yes = [tok(x, add_special_tokens=False).input_ids[0] for x in ("yes", "Yes")]
        self.no = [tok(x, add_special_tokens=False).input_ids[0] for x in ("no", "No")]
        base = model.get_base_model() if hasattr(model, "get_base_model") else model  # unwrap peft
        self.body, self.head = base.model, base.lm_head

    def _ids(self, enc0, image, text):
        """Token ids for another answer on the same image, without processing the image again."""
        msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
        t = self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        n = int(enc0.image_grid_thw[0].prod()) // self.p.image_processor.merge_size ** 2
        return self.p.tokenizer(t.replace("<|image_pad|>", "<|image_pad|>" * n, 1), add_special_tokens=False).input_ids

    def scores(self, image, answers):
        """[len(answers)] judge scores. Right-padded batch, no attention mask, each row read at its own last token."""
        enc, seqs = None, []
        for a in answers:
            text = JUDGE_PROMPT.format(q=QUESTION, a=a)
            if enc is None:
                enc = chat_inputs(self.p, image, text)
                seqs.append(enc.input_ids[0].tolist())
            else:
                seqs.append(self._ids(enc, image, text))
        n, length = len(seqs), max(len(s) for s in seqs)
        ids = torch.zeros((n, length), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
        dev, dtype = self.head.weight.device, self.head.weight.dtype
        h = self.body(input_ids=ids.to(dev), pixel_values=enc.pixel_values.repeat(n, 1).to(dev, dtype),
                      image_grid_thw=enc.image_grid_thw.repeat(n, 1).to(dev), use_cache=False).last_hidden_state
        last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
        logits = self.head(h[torch.arange(n, device=dev), last]).float()
        return torch.logsumexp(logits[:, self.yes], 1) - torch.logsumexp(logits[:, self.no], 1)

    def scores_chunked(self, image, answers, chunk=8):
        return torch.cat([self.scores(image, answers[c:c + chunk]) for c in range(0, len(answers), chunk)])
