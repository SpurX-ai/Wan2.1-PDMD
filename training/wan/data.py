"""Pinned VidProM split used by the Wan experiments."""

import hashlib
import random
from pathlib import Path

PROMPT_REPO = "gdhe17/Self-Forcing"
REVISION = "2f8b779212da279d212c22a509b66ad6552f350e"
SHA256 = "7896742f468bc8aef9e4547424d1ce0a951acdb2a82233790155401a99bf5aa5"


def split_prompts(source, count, validation_count, seed):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("VidProM checksum mismatch")
    if not 0 < count <= 42000:
        raise ValueError("The fixed Wan training pool contains 42,000 prompts")
    prompts = list(
        dict.fromkeys(s.strip() for s in raw.decode().splitlines() if s.strip())
    )
    random.Random(seed).shuffle(prompts)
    return {"train": prompts[:count], "val": prompts[42000 : 42000 + validation_count]}


def prepare(config, model, out, records=None):
    c = config["recipe"]
    if records is None:
        from huggingface_hub import hf_hub_download

        source = hf_hub_download(
            PROMPT_REPO, "vidprom_filtered_extended.txt", revision=REVISION
        )
        splits = split_prompts(
            source,
            config["prompts"],
            c["data"]["val"]["max_samples"],
            config["split_seed"],
        )
    else:
        splits = {
            s: [r["prompt"] for r in records if r["split"] == s]
            for s in ("train", "val")
        }
        if not splits["val"]:
            raise ValueError("Include a val prompt for Wan's validation preview")
    for split, texts in splits.items():
        path = out / f"{split}.txt"
        data = "\n".join(texts) + "\n"
        if path.exists() and path.read_text() != data:
            raise ValueError(
                f"Prompt split changed. Select a new output directory: {path}"
            )
        path.write_text(data)
        c["data"][split]["data_path"] = [str(path)]
    for role in (c["model"], c["model"]["fake"], c["model"]["teacher"]):
        role["pretrained_model_name_or_path"] = str(model)
    c["training"]["output_dir"] = str(out / "checkpoints")
    c["inference"]["output_dir"] = str(out / "videos")
    c["baseline_runtime"] = {
        "condition_cache_dir": str(out / "text_cache"),
        "text_cache_batch_size": 8,
    }
    c["student_sigmas"] = config["student_sigmas"]
    c["seed"] = config["seed"]


def training_command(config, model, out, records):
    prepare(config, model, out, records)
    return [Path(__file__).with_name("train.py"), "--config", out / "recipe.json"]
