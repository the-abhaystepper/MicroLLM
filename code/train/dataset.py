from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

EOS_TOKEN = "<|endoftext|>"


def iter_tinystories(path: str | Path, bufsize: int = 8 * 1024 * 1024) -> Iterator[str]:
    buf = ""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        while True:
            chunk = f.read(bufsize)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(EOS_TOKEN)
            buf = parts.pop()
            for part in parts:
                text = part.strip()
                if text:
                    yield text
        tail = buf.strip()
        if tail:
            yield tail


def iter_jsonl(path: str | Path) -> Iterator[str]:
    path = Path(path)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = str(json.loads(line).get("text", "")).strip()
            if text:
                yield text


def iter_documents(path: str | Path) -> Iterator[str]:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.rglob("*.jsonl")) + sorted(path.rglob("*.jsonl.gz"))
        if not files:
            raise FileNotFoundError(str(path))
        for fp in files:
            yield from iter_jsonl(fp)
        return
    name = path.name.lower()
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        yield from iter_jsonl(path)
        return
    yield from iter_tinystories(path)


def load_meta(bin_path: str | Path) -> dict:
    meta_path = Path(bin_path).with_suffix(".json")
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


class PackedBinDataset(Dataset):
    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(str(self.bin_path))
        self.seq_len = int(seq_len)
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        n = int(self.data.shape[0])
        self.n_samples = (n - 1) // self.seq_len
        if self.n_samples <= 0:
            raise ValueError(f"{self.bin_path} too short")
        self.meta = load_meta(self.bin_path)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        seq = np.array(self.data[start : start + self.seq_len + 1], dtype=np.int64, copy=True)
        return torch.from_numpy(seq[:-1]), torch.from_numpy(seq[1:])

    @property
    def n_tokens(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_bytes(self) -> int | None:
        v = self.meta.get("n_bytes")
        return int(v) if v is not None else None
