from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import count_params, load_model
from train.dataset import PackedBinDataset


@torch.no_grad()
def val_metrics(model, loader, device: torch.device) -> dict:
    model.eval()
    total_ce = 0.0
    total_correct = 0
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_ce += float(loss.item())
        total_correct += int((logits.argmax(dim=-1) == y).sum().item())
        n += int(y.numel())
    ce = total_ce / max(1, n)
    return {
        "tokens": n,
        "ce_nats": ce,
        "ppl": math.exp(min(20.0, ce)),
        "bits_per_token": ce / math.log(2.0),
        "top1_acc": total_correct / max(1, n),
    }


def unigram_token_ce(ids: np.ndarray) -> float:
    counts = np.bincount(ids.astype(np.int64)).astype(np.float64)
    p = counts[counts > 0]
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/best")
    p.add_argument("--val-bin", type=str, default="data/packed/val.bin")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--out", type=str, default="eval/reports/tinystories_val.json")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.ckpt), device=device)
    ds = PackedBinDataset(args.val_bin, args.seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    metrics = val_metrics(model, loader, device)
    uni = unigram_token_ce(np.asarray(ds.data))
    n_bytes = ds.n_bytes
    report = {
        "ckpt": str(Path(args.ckpt)),
        "params": count_params(model),
        "unigram_ppl": math.exp(uni),
        "bits_per_byte": (metrics["bits_per_token"] * ds.n_tokens / n_bytes) if n_bytes else None,
        **metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['ppl']:.3f} {report['ce_nats']:.4f} {report['top1_acc']:.3f}")


if __name__ == "__main__":
    main()
