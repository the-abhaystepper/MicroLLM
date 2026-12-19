from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import PARAM_CAP, MicroLLM, MicroLLMConfig, count_params, load_weights, save_weights
from train.dataset import PackedBinDataset


def cosine_lr(tokens: int, max_tokens: int, peak: float, warmup_frac: float, min_ratio: float) -> float:
    warmup = max(1, int(max_tokens * warmup_frac))
    if tokens < warmup:
        return peak * tokens / warmup
    progress = min(1.0, max(0.0, (tokens - warmup) / max(1, max_tokens - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (min_ratio + (1.0 - min_ratio) * cosine)


def build_optimizer(model: MicroLLM, cfg: dict[str, Any]) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(cfg["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(cfg["lr"]),
        betas=(float(cfg["beta1"]), float(cfg["beta2"])),
        eps=float(cfg["eps"]),
    )


@torch.no_grad()
def eval_ce(model: MicroLLM, loader: DataLoader, device: torch.device, max_batches: int = 50) -> float:
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    try:
        for i, (x, y) in enumerate(loader):
            if i >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            total += float(loss.item()) * y.numel()
            n += y.numel()
    finally:
        model.train(was_training)
    return total / max(1, n)


def _is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


class Trainer:
    def __init__(self, train_cfg: dict[str, Any], model_cfg: MicroLLMConfig) -> None:
        self.cfg = train_cfg
        self.model_cfg = model_cfg
        self.ckpt_dir = Path(train_cfg["ckpt_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = int(train_cfg["seq_len"])
        if self.seq_len > model_cfg.seq_len:
            raise ValueError("seq_len exceeds model context")
        self.microbatch = int(train_cfg["microbatch"])
        self.global_tok = int(train_cfg["global_tokens_per_step"])
        self.accum = max(1, self.global_tok // (self.microbatch * self.seq_len))
        self.max_tokens = int(train_cfg["max_tokens"])
        self.use_fp16 = self.device.type == "cuda" and str(train_cfg.get("precision", "fp16")) == "fp16"
        self.tokens_seen = 0
        self.step = 0
        self.best_val = float("inf")
        self.pin_memory = bool(train_cfg.get("pin_memory", True)) and self.device.type == "cuda"
        self.train_ds = PackedBinDataset(train_cfg["train_bin"], self.seq_len)
        if len(self.train_ds) < self.microbatch:
            raise ValueError("train bin shorter than microbatch")
        val_path = train_cfg.get("val_bin")
        self.val_ds = PackedBinDataset(val_path, self.seq_len) if val_path and Path(val_path).exists() else None
        self.model = MicroLLM(model_cfg).to(self.device)
        if count_params(self.model) >= PARAM_CAP:
            raise RuntimeError("parameter cap exceeded")
        self.model.gradient_checkpointing = bool(train_cfg.get("activation_checkpointing", True))
        if bool(train_cfg.get("compile", False)):
            self.model = torch.compile(self.model)  # type: ignore[assignment]
        self.opt = build_optimizer(self.model, train_cfg)
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)
        except TypeError:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_fp16)

    def _loader(self, ds: PackedBinDataset, batch: int, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch,
            shuffle=shuffle,
            num_workers=int(self.cfg.get("num_workers", 0)),
            pin_memory=self.pin_memory,
            drop_last=True,
        )

    def _set_lr(self) -> float:
        lr = cosine_lr(
            self.tokens_seen,
            self.max_tokens,
            float(self.cfg["lr"]),
            float(self.cfg["warmup_frac"]),
            float(self.cfg["min_lr_ratio"]),
        )
        for g in self.opt.param_groups:
            g["lr"] = lr
        return lr

    def _save(self, tag: str) -> Path:
        out = self.ckpt_dir / tag
        out.mkdir(parents=True, exist_ok=True)
        save_weights(self.model, out / "model.safetensors")
        self.model_cfg.save_yaml(out / "config.yaml")
        tok_src = Path(self.cfg.get("tokenizer", "tokenizer/tokenizer.json"))
        if tok_src.exists():
            shutil.copy2(tok_src, out / "tokenizer.json")
        torch.save(
            {
                "optimizer": self.opt.state_dict(),
                "scaler": self.scaler.state_dict(),
                "tokens_seen": self.tokens_seen,
                "step": self.step,
                "best_val": self.best_val,
                "microbatch": self.microbatch,
                "accum": self.accum,
                "train_cfg": self.cfg,
            },
            out / "optimizer.pt",
        )
        return out

    def _prune(self) -> None:
        keep = int(self.cfg.get("keep_last", 3))
        steps = sorted(
            [p for p in self.ckpt_dir.glob("step_*") if p.is_dir()],
            key=lambda p: int(p.name.split("_")[1]),
        )
        for old in steps[:-keep]:
            shutil.rmtree(old, ignore_errors=True)

    def resume(self, path: str | Path) -> None:
        path = Path(path)
        load_weights(self.model, path / "model.safetensors", device=self.device)
        state = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=False)
        self.opt.load_state_dict(state["optimizer"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        self.tokens_seen = int(state.get("tokens_seen", 0))
        self.step = int(state.get("step", 0))
        self.best_val = float(state.get("best_val", float("inf")))
        self.microbatch = int(state.get("microbatch", self.microbatch))
        self.accum = int(state.get("accum", self.accum))

    def _reduce_batch(self) -> None:
        if self.microbatch <= 1:
            if self.pin_memory:
                self.pin_memory = False
                return
            if self.seq_len > 256:
                self.seq_len = 256
                self.train_ds = PackedBinDataset(self.cfg["train_bin"], self.seq_len)
                if self.val_ds is not None:
                    self.val_ds = PackedBinDataset(self.cfg["val_bin"], self.seq_len)
                self.accum = max(1, self.global_tok // (self.microbatch * self.seq_len))
                return
            raise RuntimeError("OOM")
        self.microbatch = 2 if self.microbatch > 2 else 1
        self.accum = max(1, self.global_tok // (self.microbatch * self.seq_len))

    def _one_accum(self, loader_iter, loader):
        x, y = next(loader_iter)
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_fp16):
            logits = self.model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        self.scaler.scale(loss / self.accum).backward()
        return float(loss.item()), loader_iter, loader

    def fit(self) -> None:
        t0 = time.perf_counter()
        tokens_at_t0 = self.tokens_seen
        save_every = int(self.cfg.get("save_every_tokens", 10_000_000))
        eval_every = int(self.cfg.get("eval_every_tokens", 10_000_000))
        log_every = int(self.cfg.get("log_every_steps", 20))
        next_save = ((self.tokens_seen // save_every) + 1) * save_every
        next_eval = ((self.tokens_seen // eval_every) + 1) * eval_every

        def make_iter():
            loader = self._loader(self.train_ds, self.microbatch, shuffle=True)
            return iter(loader), loader

        loader_iter, loader = make_iter()
        self.model.train()
        self.opt.zero_grad(set_to_none=True)

        while self.tokens_seen < self.max_tokens:
            lr = self._set_lr()
            step_loss = 0.0
            oom = False
            for _ in range(self.accum):
                try:
                    last_loss, loader_iter, loader = self._one_accum(loader_iter, loader)
                    step_loss += last_loss
                except StopIteration:
                    loader_iter, loader = make_iter()
                    last_loss, loader_iter, loader = self._one_accum(loader_iter, loader)
                    step_loss += last_loss
                except RuntimeError as err:
                    if not _is_oom(err):
                        raise
                    oom = True
                    self.opt.zero_grad(set_to_none=True)
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
                    self._reduce_batch()
                    loader_iter, loader = make_iter()
                    break
            if oom:
                continue

            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg["grad_clip"]))
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)

            self.tokens_seen += self.microbatch * self.seq_len * self.accum
            self.step += 1
            avg_loss = step_loss / self.accum
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_s = (self.tokens_seen - tokens_at_t0) / elapsed

            if self.step % log_every == 0:
                print(f"{self.step} {self.tokens_seen} {avg_loss:.4f} {tok_s:.0f}")

            if self.tokens_seen >= next_eval and self.val_ds is not None:
                val_loader = self._loader(self.val_ds, max(1, self.microbatch), shuffle=False)
                val_ce = eval_ce(self.model, val_loader, self.device)
                if val_ce < self.best_val:
                    self.best_val = val_ce
                    self._save("best")
                next_eval += eval_every

            if self.tokens_seen >= next_save:
                self._save(f"step_{self.tokens_seen:012d}")
                self._prune()
                next_save += save_every

        self._save(f"step_{self.tokens_seen:012d}")
        if self.val_ds is not None:
            val_loader = self._loader(self.val_ds, max(1, self.microbatch), shuffle=False)
            val_ce = eval_ce(self.model, val_loader, self.device)
            if val_ce <= self.best_val:
                self.best_val = val_ce
                self._save("best")
        else:
            self._save("best")
