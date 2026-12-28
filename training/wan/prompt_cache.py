"""Native frozen UMT5 encoding in small batches, disk-backed unpadded contexts."""

import gc
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path


def install(config):
    import torch
    from lightx2v_train.model_zoo.wan.wan_t2v import WanT2VModel
    from lightx2v_train.utils.constants import WAN_NEGATIVE_PROMPT
    from safetensors.torch import load_file, save_file

    settings = config["baseline_runtime"]
    texts = []
    for split in ("val", "train"):
        for path in config["data"].get(split, {}).get("data_path", []):
            texts.extend(
                x.strip() for x in Path(path).read_text().splitlines() if x.strip()
            )
    texts = list(dict.fromkeys([WAN_NEGATIVE_PROMPT] + texts))
    descriptor = {
        "model": str(Path(config["model"]["pretrained_model_name_or_path"]).resolve()),
        "text_len": config["model"].get("max_sequence_length", 512),
        "t5_dtype": config["model"].get("t5_dtype", "bf16"),
        "implementation": "native LightX2V 3c134352 Wan UMT5; unpadded v1",
    }
    identity = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True).encode()
    ).hexdigest()[:16]
    directory = Path(settings["condition_cache_dir"]) / identity
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "encoder.json").write_text(json.dumps(descriptor, indent=2) + "\n")

    def filename(text):
        key = hashlib.sha256(text.encode()).hexdigest()
        return directory / key[:2] / (key + ".safetensors")

    original_load = WanT2VModel.load_components
    original_encode = WanT2VModel.encode_condition

    def load(self, **kwargs):
        need = kwargs["load_condition_encoder"]
        missing = (
            [text for text in texts if not filename(text).exists()] if need else []
        )
        if not missing:
            kwargs["load_condition_encoder"] = False
        original_load(self, **kwargs)
        if not need:
            return
        started = time.monotonic()
        batch_size = int(settings.get("text_cache_batch_size", 8))
        if missing:
            with torch.no_grad():
                # Verify cached storage/padding, not a new text representation.
                for offset in range(0, len(missing), batch_size):
                    batch = missing[offset : offset + batch_size]
                    contexts = self.text_encoder(batch, self.device)
                    for text, context in zip(batch, contexts):
                        path = filename(text)
                        path.parent.mkdir(exist_ok=True)
                        tmp = path.with_suffix(".tmp")
                        save_file(
                            {"context": context.detach().contiguous().cpu()}, str(tmp)
                        )
                        tmp.replace(path)
                    if (
                        offset == 0
                        or (offset + batch_size) % 256 == 0
                        or offset + batch_size >= len(missing)
                    ):
                        print(
                            f"Native compact cache {min(offset + batch_size, len(missing))}/{len(missing)}; {time.monotonic() - started:.1f}s",
                            flush=True,
                        )
        if self.text_encoder is not None:
            self.text_encoder.model.cpu()
            self.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
        (directory / "last_completed.json").write_text(
            json.dumps(
                {
                    "prompts": len(texts),
                    "seconds": time.monotonic() - started,
                    "unix_time": time.time(),
                }
            )
            + "\n"
        )
        print(
            f"Native compact cache ready: {len(texts)} prompts; {directory}", flush=True
        )

    @lru_cache(maxsize=64)
    def context(text):
        return load_file(str(filename(text)))["context"]

    def encode(self, sample):
        conditioning = sample["conditioning"]
        if conditioning.get("positive") is not None:
            return original_encode(self, sample)
        prompt = conditioning.get("prompt", "")
        if not isinstance(prompt, str):
            if len(prompt) != 1:
                raise ValueError("Physical prompt batch must be one")
            prompt = prompt[0]
        return {
            "prompt_embed": self._pad_contexts(
                [context(prompt)], device=self.device, dtype=self.running_dtype
            )
        }

    WanT2VModel.load_components = load
    WanT2VModel.encode_condition = encode
