"""Prepare a reproducible run, then dispatch to its native training engine."""

import argparse
import fcntl
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from records import read_records

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from registry import MODELS


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def model_path(args, config, files):
    if args.model_dir:
        model = args.model_dir.resolve()
    else:
        from huggingface_hub import snapshot_download

        model = Path(
            snapshot_download(
                config["model_id"], revision=config["revision"], allow_patterns=files
            )
        )
    for pattern in files:
        if not any(p.is_file() for p in model.glob(pattern)):
            raise FileNotFoundError(f"Missing {pattern} in {model}")
    return model


def launch(n, *args):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={n}",
            *map(str, args),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", choices=sorted({p["train"] for p in MODELS.values() if "train" in p})
    )
    parser.add_argument(
        "--config", type=Path, help="JSON recipe; default configs/<backend>.json"
    )
    parser.add_argument(
        "--output", type=Path, help="Run directory; reused for checkpoint resume"
    )
    parser.add_argument(
        "--model-dir", type=Path, help="Existing native model root; skip model download"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--manifest",
        type=Path,
        help="Training JSONL with prompt and train/val split",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="One complete student/fake update cycle"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare inputs and resolved recipe, then exit",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print effective settings without network or GPUs",
    )
    group.add_argument(
        "--hf-dataset",
        help="HF dataset repository containing a prompt JSONL file",
    )
    parser.add_argument("--dataset-file", default="train.jsonl")
    parser.add_argument("--dataset-revision", help="HF dataset branch, tag or commit")
    parser.add_argument(
        "--data-check",
        action="store_true",
        help="Read the manifest and print split counts without loading the model",
    )
    args = parser.parse_args()
    preset = MODELS[os.environ.get("PDMD_MODEL", args.backend)]
    config_name = preset.get("training_config", args.backend)
    config_path = args.config or ROOT / "configs" / f"{config_name}.json"
    config = json.loads(config_path.read_text())
    config.setdefault("model_id", preset["repo"])
    config.setdefault("revision", preset["revision"])
    recipe = config["recipe"]
    n = config["gpus"]
    if n != 1:
        parser.error("Wan training requires one GPU")
    if args.smoke:
        config["prompts"] = 8
        recipe["training"].update(max_train_iters=1, save_every_iters=1)
        recipe["inference"]["infer_every_iters"] = 1
        recipe["data"]["val"]["max_samples"] = 1
    if args.check:
        print(json.dumps(config, indent=2))
        return
    task = preset["task"]
    source = args.dataset_file if args.hf_dataset else args.manifest
    if not source and (args.smoke or args.data_check):
        source = ROOT.parent / "samples" / f"{task}.jsonl"
    args.records = (
        read_records(source, args.hf_dataset, args.dataset_revision)
        if source
        else None
    )
    if args.data_check:
        if args.records is None:
            parser.error("--data-check expects a JSONL dataset")
        print(
            json.dumps(
                {
                    s: sum(row["split"] == s for row in args.records)
                    for s in ("train", "val")
                }
            )
        )
        return
    if not args.prepare_only:
        import torch

        if torch.cuda.device_count() < n:
            parser.error(
                f"Expected {n} visible CUDA devices, found {torch.cuda.device_count()}"
            )
    tag = args.backend + ("-smoke" if args.smoke else "")
    out = (args.output or ROOT.parent / "runs" / tag).resolve()
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = model_path(args, config, preset["files"])
        backend = importlib.import_module(f"training.{args.backend}.data")
        command = backend.training_command(config, model, out, args.records)
        path = out / "recipe.json"
        if path.exists() and json.loads(path.read_text()) != recipe:
            parser.error(f"Settings or data changed in {out}. Choose a new --output.")
        write_json(path, recipe)
        print(f"Prepared {args.backend} at {out}", flush=True)
        if not args.prepare_only:
            launch(n, *command)


if __name__ == "__main__":
    main()
