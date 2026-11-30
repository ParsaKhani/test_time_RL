"""Builds the manifests from the exact split IDs in splits/.

  python prepare_data.py source --imagenet-val /path/to/imagenet/val      # val/<synset>/*.JPEG
  python prepare_data.py imageneta            (also: imagenetr imagenetv2 imagenetsketch clipart painting)

source     -> data/source_train.jsonl (32,000 images), data/source_dev.jsonl (4,000): ImageNet-1k val, 800 source classes
<target>   -> data/<target>_adapt.json (500 images, order matters), data/<target>_eval.json (1,000 images)
Each target record is {"id", "image_path", "name", "aliases", "match"}.
Names in the adapt files are never read by adapt.py.
"""
import argparse
import io
import json
import os
import re

from common import read_json

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "splits")


def synset_names():
    """WordNet synset id -> first lemma (table shipped with timm)."""
    import timm
    path = os.path.join(os.path.dirname(timm.__file__), "data", "_info", "imagenet_synset_to_lemma.txt")
    with open(path) as f:
        return {a: b.split(",")[0].strip() for a, b in (l.rstrip("\n").split("\t") for l in f if "\t" in l)}


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def source(imagenet_val, out):
    names = synset_names()
    for part in ("train", "dev"):
        with open(os.path.join(SPLITS, f"source_{part}.txt")) as f, open(os.path.join(out, f"source_{part}.jsonl"), "w") as g:
            for i, line in enumerate(f):
                rel = line.strip()
                path = os.path.abspath(os.path.join(imagenet_val, rel))
                assert os.path.exists(path), path
                g.write(json.dumps({"id": i, "image_path": path, "name": names[rel.split("/")[0]]}) + "\n")


# Each loader yields (candidate_id, PIL image, name, aliases) for the candidate ids it is asked for.
def imageneta(want):
    from datasets import load_dataset
    ds = load_dataset("barkermrl/imagenet-a", split="train")
    synsets, names = ds.features["label"].names, synset_names()
    for i in sorted(want):
        ex = ds[i]
        yield i, ex["image"], names[synsets[ex["label"]]], []


def webdataset(want, repo, split, names_repo, per_class, cls_of):
    """Class-balanced stream sample; the candidate id is the position in that sample."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(names_repo, "classnames.txt", repo_type="dataset")) as f:
        names = [l.strip() for l in f if l.strip()]
    seen, idx, field = {}, 0, None
    for ex in load_dataset(repo, split=split, streaming=True):
        field = field or next(k for k in ("jpg", "jpeg", "webp", "image", "png") if k in ex)
        c = cls_of(ex)
        if c is None or c >= len(names) or seen.get(c, 0) >= per_class:
            continue
        seen[c] = seen.get(c, 0) + 1
        if idx in want:
            yield idx, ex[field], names[c], []
        idx += 1
        if idx > max(want):
            break


def _key_class(ex):
    m = re.search(r"/(\d+)/", ex["__key__"])
    return int(m.group(1)) if m else None


def imagenetr(want):
    r = "clip-benchmark/wds_imagenet-r"
    return webdataset(want, r, "test", r, 10, lambda ex: ex["cls"])


def imagenetsketch(want):
    r = "clip-benchmark/wds_imagenet_sketch"
    return webdataset(want, r, "test", r, 2, lambda ex: ex["cls"])


def imagenetv2(want):
    return webdataset(want, "vaishaal/ImageNetV2", "train", "clip-benchmark/wds_imagenet_sketch", 2, _key_class)


def domainnet(want):
    """DomainNet test classes whose name is also an ImageNet-1k class name; candidate id = parquet row."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    repo = "wltjr1007/DomainNet"
    path = hf_hub_download(repo, "data/test-00000-of-00001.parquet", repo_type="dataset")
    meta = json.loads(pq.read_schema(path).metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    imagenet = {}
    for n in read_json(os.path.join(SPLITS, "imagenet_class_names.json")):
        imagenet.setdefault(norm_name(n), n)
    table = pq.read_table(path)
    labels, images = table.column("label").to_pylist(), table.column("image")
    for i in sorted(want):
        name = names[labels[i]].replace("_", " ")
        alias = imagenet[norm_name(name)]
        yield i, Image.open(io.BytesIO(images[i].as_py()["bytes"])), name, [alias] if norm_name(alias) != norm_name(name) else []


LOADERS = {"imageneta": imageneta, "imagenetr": imagenetr, "imagenetv2": imagenetv2, "imagenetsketch": imagenetsketch,
           "clipart": domainnet, "painting": domainnet}


MATCH = {"imagenetv2": "head_noun", "imagenetsketch": "head_noun"}


def target(name, out):
    split = read_json(os.path.join(SPLITS, f"{name}.json"))
    image_dir = os.path.abspath(os.path.join(out, "images", name))
    os.makedirs(image_dir, exist_ok=True)
    records = {}
    for i, image, label, aliases in LOADERS[name](set(split["adapt"]) | set(split["eval"])):
        path = os.path.join(image_dir, f"{i}.jpg")
        image = image.convert("RGB")
        if name in ("clipart", "painting") and max(image.size) > 1536:
            s = 1536 / max(image.size)
            image = image.resize((max(1, int(image.width * s)), max(1, int(image.height * s))))
        image.save(path, quality=92)
        records[i] = {"id": i, "image_path": path, "name": label, "aliases": aliases,
                      "match": MATCH.get(name, "strict")}
    for part in ("adapt", "eval"):
        missing = [i for i in split[part] if i not in records]
        assert not missing, f"{name}/{part}: {len(missing)} candidate ids not found"
        with open(os.path.join(out, f"{name}_{part}.json"), "w") as f:
            json.dump([records[i] for i in split[part]], f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["source"] + list(LOADERS))
    ap.add_argument("--imagenet-val", help="required for 'source'")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dataset == "source":
        assert a.imagenet_val, "--imagenet-val is required"
        source(a.imagenet_val, a.out)
    else:
        target(a.dataset, a.out)
