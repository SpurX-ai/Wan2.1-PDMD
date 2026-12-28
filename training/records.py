"""JSONL conditions for Wan text-to-video training."""

import json
from pathlib import Path, PurePosixPath


def hub_file(path):
    name = PurePosixPath(path)
    if name.is_absolute() or ".." in name.parts or not name.name or "\\" in path:
        raise ValueError(f"Expected a repository-relative file: {path}")
    return name.as_posix()


def read_records(manifest, dataset=None, revision=None):
    if dataset:
        from huggingface_hub import HfApi, hf_hub_download

        file = hub_file(str(manifest))
        commit = HfApi().dataset_info(dataset, revision=revision).sha

        manifest = Path(hf_hub_download(dataset, file, repo_type="dataset", revision=commit))
    else:
        manifest = Path(manifest)

    records = []
    for number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt")
        split = row.get("split", "train")
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or split not in ("train", "val")
        ):
            raise ValueError(
                f"{manifest}:{number}: expected prompt and optional train/val split"
            )
        item = {"prompt": prompt.strip(), "split": split}
        records.append(item)
    if not any(row["split"] == "train" for row in records):
        raise ValueError("Provide at least one training sample")
    if not any(row["split"] == "val" for row in records):
        raise ValueError("Include a val prompt for Wan validation")
    return records
