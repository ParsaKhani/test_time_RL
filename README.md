# Beyond Majority Vote: Judge-Guided Test-Time Reinforcement Learning for Vision-Language Models

[**Paper (arXiv:2611.36766)**](https://arxiv.org/abs/2611.36766)

Test-time reinforcement learning (RL) adapts a vision-language model (VLM) to a new distribution using only
unlabeled questions. The model samples several answers to each question, and the usual reward favors the answer that
most samples agree on. This works on multiple-choice questions, where the prompt lists the candidate answers. It often
fails on open-ended questions, where the model must produce the answer itself: a correct answer the model already
samples can lose the vote to a frequent mistake, and RL then reinforces the mistake.

We instead reward each answer by combining how often it is sampled with the score of a **learned judge**. The judge is
a LoRA adapter on the same VLM, trained once on labeled source data to check each answer against the image and
question. It stays frozen during adaptation, and the adapted model answers without it.

![Method overview](assets/method.png)

## Method

**Judge.** The judge sees an image, a question and a proposed answer, and is asked whether the answer is correct.
Its learned score is

    s(x) = logit("yes") - logit("no")

To train it, the base VLM samples 32 answers for each labeled source image, and each answer is marked correct or
incorrect using the label. The judge adapter learns from these answers with a class-balanced yes/no loss and a
ranking loss that puts correct answers above incorrect ones for the same image.

**Reward.** For each target image, the policy samples `K` answers. Each distinct answer `x`, sampled `n(x)` times,
gets

    z(x) = s(x) + w * log(n(x) / K)
    r(x) = softmax(z)[x]          (softmax over the distinct answers)

The judge score decides which answers are likely correct, and the frequency term keeps the model's own preference
(`w = 1`). A correct answer that only a few samples gave can still receive the highest reward.

**Adaptation.** GRPO trains a separate policy LoRA adapter with this reward. The judge and policy adapters share the
same frozen base weights, and only the policy is updated. No target labels are used.

**Inference.** The adapted policy answers on its own with greedy decoding. The judge is not used.

## Contents

- **Model:** Qwen2.5-VL-7B-Instruct, open-ended object recognition
- **Source data (judge training):** ImageNet-1k validation images from 800 classes
- **Target data:** ImageNet-A, ImageNet-R, ImageNet-V2, ImageNet-Sketch, DomainNet Clipart and DomainNet Painting
- **Rewards:** `judge` (ours) and `ttrv` (agreement baseline)

| File | Purpose |
|---|---|
| `prepare_data.py` | Builds source and target manifests from the image IDs in `splits/` |
| `gen_source_answers.py` | Samples base-model answers on source images and labels them |
| `train_judge.py` | Trains the judge adapter |
| `judge.py` | Computes judge scores |
| `adapt.py` | Runs test-time RL with the `judge` or `ttrv` reward |
| `evaluate.py` | Greedy evaluation of the base or adapted model |
| `common.py` | Shared prompt, model loading, answer extraction and grading |

## Setup

```bash
pip install -r requirements.txt
```

The experiments used torch 2.5.1, peft 0.18.0, qwen-vl-utils 0.0.14 and a development build of transformers
(5.10.0.dev0). `judge.py` and `adapt.py` use model internals (`model.model`, `lm_head`, `get_rope_index`), so check
these first with a different transformers version.

## Usage

**1. Prepare source data and label base-model answers.** 32,000 training and 4,000 dev images.

```bash
python prepare_data.py source --imagenet-val /path/to/imagenet/val
```
```bash
python gen_source_answers.py --manifest data/source_train.jsonl --out data/answers_train.jsonl
```
```bash
python gen_source_answers.py --manifest data/source_dev.jsonl --out data/answers_dev.jsonl
```

**2. Train the judge.** One epoch. The checkpoint is selected on source dev only.

```bash
torchrun --nproc_per_node 2 train_judge.py --q-per-step 4
```

On one GPU, use `python train_judge.py --q-per-step 8`.

**3. Prepare target data.** Use any of `imageneta`, `imagenetr`, `imagenetv2`, `imagenetsketch`, `clipart` or
`painting`. Each has 500 adaptation and 1,000 evaluation images, with no overlap.

```bash
python prepare_data.py imageneta
```

**4. Adapt at test time.** GRPO with a LoRA (r=16) on the language model, 32 samples per image (16 receive gradients),
8 images per step, 2 epochs (126 steps), learning rate 1e-5, no KL term.

```bash
python adapt.py --data data/imageneta_adapt.json --reward judge --judge checkpoints/judge/best --out runs/imageneta_judge
```

For the agreement baseline:

```bash
python adapt.py --data data/imageneta_adapt.json --reward ttrv --out runs/imageneta_ttrv
```

**5. Evaluate.** Omit `--lora` to evaluate the base model.

```bash
python evaluate.py --data data/imageneta_eval.json --lora runs/imageneta_judge/lora --out results/imageneta_judge.jsonl
```

## Data

Datasets are not redistributed. `prepare_data.py` reads ImageNet from your own copy and downloads the targets from
Hugging Face (`barkermrl/imagenet-a`, `clip-benchmark/wds_imagenet-r`, `clip-benchmark/wds_imagenet_sketch`,
`vaishaal/ImageNetV2`, `wltjr1007/DomainNet`). Follow each dataset's license. For ImageNet-R, ImageNet-V2 and
ImageNet-Sketch, the split IDs are positions in a class-balanced sample of the dataset stream, so they assume the
Hugging Face file order has not changed.

## Citation

```bibtex
@article{esmaeilkhani2026beyond,
  title   = {Beyond Majority Vote: Judge-Guided Test-Time Reinforcement Learning for Vision-Language Models},
  author  = {Esmaeilkhani, Parsa and Latecki, Longin Jan},
  journal = {arXiv preprint arXiv:2611.36766},
  year    = {2026}
}
```
