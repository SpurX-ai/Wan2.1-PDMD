"""Generate a video with a Wan PDMD student."""

import argparse
import hashlib
import importlib
import os
import tempfile
from pathlib import Path

from registry import MODELS, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--weights", type=Path, help="Use a local Student checkpoint"
    )
    parser.add_argument(
        "--base", type=Path, help="Use an existing native base model directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New .mp4 file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    args = parser.parse_args()
    recipe = MODELS[args.model]
    if not args.prompt.strip():
        parser.error("Provide a nonempty prompt")
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("--output must be a new .mp4 file")
    if args.base and not args.base.is_dir():
        parser.error(f"Base directory not found: {args.base}")
    multiple = recipe["multiple"]
    for axis in ("width", "height"):
        v = getattr(args, axis)
        if v is None:
            setattr(args, axis, recipe[axis])
        elif v <= 0 or v % multiple:
            parser.error(f"{axis} must be a positive multiple of {multiple}")
    weights = (
        args.weights
        or Path(os.environ.get("PDMD_WEIGHTS_DIR", ROOT / "weights"))
        / recipe["student"]
    )
    repo = os.environ.get("PDMD_HF_REPO") or recipe.get("student_repo")
    if not args.weights and not weights.is_file() and repo:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RepositoryNotFoundError

        revision = os.environ.get("PDMD_HF_REVISION")
        if not revision and repo == recipe.get("student_repo"):
            revision = recipe.get("student_revision")
        try:
            weights = Path(hf_hub_download(repo, recipe["student"], revision=revision))
        except RepositoryNotFoundError:
            parser.error(
                f"Cannot access {repo}. Check the repository name and read access, "
                "then run 'uvx hf auth login' or set HF_TOKEN."
            )
    if not weights.is_file():
        parser.error(
            f"Missing {weights}. Pass a student checkpoint from training with --weights."
        )
    if not args.weights:
        with weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != recipe["sha256"]:
                parser.error(f"Incorrect released checkpoint: {weights}")
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if args.base is None:
        from huggingface_hub import snapshot_download

        args.base = Path(
            snapshot_download(
                recipe["repo"],
                revision=recipe["revision"],
                allow_patterns=recipe["files"],
            )
        )
    generate = importlib.import_module(recipe["engine"]).generate
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=args.output.parent) as tmp,
        torch.inference_mode(),
    ):
        result = Path(tmp) / "result.mp4"
        generate(args, recipe, weights, result)
        os.link(result, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
