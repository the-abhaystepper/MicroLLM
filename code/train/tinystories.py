from __future__ import annotations

import os
from pathlib import Path

REPO_ID = "roneneldan/TinyStories"
SPLITS = {
    "train": "TinyStoriesV2-GPT4-train.txt",
    "valid": "TinyStoriesV2-GPT4-valid.txt",
    "val": "TinyStoriesV2-GPT4-valid.txt",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def hf_home() -> Path:
    root = repo_root() / "data" / "hf_cache"
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(root / "hub"))
    return root


def download_tinystories(split: str = "train") -> Path:
    from huggingface_hub import hf_hub_download

    if split not in SPLITS:
        raise ValueError(split)
    hf_home()
    return Path(
        hf_hub_download(repo_id=REPO_ID, filename=SPLITS[split], repo_type="dataset")
    )
