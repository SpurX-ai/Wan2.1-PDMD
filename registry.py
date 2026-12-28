"""Model presets shared by training and inference."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / "models.json").read_text())

if __name__ == "__main__":
    name = sys.argv[1]
    if name not in MODELS:
        sys.exit(f"Unknown model {name!r}. Choose from {', '.join(MODELS)}")
    print(MODELS[name]["engine"])
