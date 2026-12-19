from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

PARAM_CAP = 5_000_000


@dataclass
class MicroLLMConfig:
    vocab_size: int = 4096
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 8
    d_ff: int = 512
    seq_len: int = 512
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-5
    dropout: float = 0.0
    tied: bool = True

    def __post_init__(self) -> None:
        if not self.tied:
            raise ValueError("tied embeddings are required")
        if self.d_model % self.n_head != 0:
            raise ValueError(f"d_model={self.d_model} must divide n_head={self.n_head}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MicroLLMConfig":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in allowed})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MicroLLMConfig":
        return cls.from_dict(load_yaml(path))


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"expected mapping in {path}")
    return data
