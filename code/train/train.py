from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from model import MicroLLMConfig, load_yaml
from train.prepare import ensure_tinystories
from train.trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/train/default.yaml")
    p.add_argument("--model-config", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--microbatch", type=int, default=None)
    p.add_argument("--skip-prepare", action="store_true")
    args = p.parse_args()
    cfg = load_yaml(args.config)
    if args.model_config:
        cfg["model_config"] = args.model_config
    if args.max_tokens is not None:
        cfg["max_tokens"] = args.max_tokens
    if args.train_bin:
        cfg["train_bin"] = args.train_bin
    if args.val_bin:
        cfg["val_bin"] = args.val_bin
    if args.microbatch is not None:
        cfg["microbatch"] = args.microbatch
    if not args.skip_prepare:
        paths = ensure_tinystories(
            tokenizer_path=Path(cfg.get("tokenizer", "tokenizer/tokenizer.json")),
            train_bin=Path(cfg["train_bin"]),
            val_bin=Path(cfg["val_bin"]) if cfg.get("val_bin") else None,
            seq_len=int(cfg.get("seq_len", 512)),
        )
        cfg["train_bin"] = str(paths["train_bin"])
        if cfg.get("val_bin"):
            cfg["val_bin"] = str(paths["val_bin"])
    set_seed(int(cfg.get("seed", 42)))
    trainer = Trainer(cfg, MicroLLMConfig.from_yaml(cfg["model_config"]))
    if args.resume:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
