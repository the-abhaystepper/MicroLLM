from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProc
from tokenizers.trainers import BpeTrainer

from model import load_yaml
from train.dataset import EOS_TOKEN, iter_documents
from train.tinystories import download_tinystories, repo_root


def iter_sample(path: Path, max_chars: int):
    used = 0
    for text in iter_documents(path):
        yield text
        used += len(text)
        if max_chars > 0 and used >= max_chars:
            return


def train_bpe(input_path: Path, out_path: Path, vocab_size: int, max_chars: int, min_frequency: int) -> Path:
    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.decoder = ByteLevelDecoder()
    tokenizer.post_processor = ByteLevelProc(trim_offsets=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[EOS_TOKEN],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(iter_sample(input_path, max_chars), trainer=trainer)
    if tokenizer.token_to_id(EOS_TOKEN) is None:
        raise RuntimeError("missing eos token")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return out_path


def pack(input_path: Path, tokenizer_path: Path, out_bin: Path, seq_len: int) -> Path:
    tok = Tokenizer.from_file(str(tokenizer_path))
    eos_id = tok.token_to_id(EOS_TOKEN)
    if eos_id is None:
        raise RuntimeError("missing eos token")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    n_tokens = 0
    n_bytes = 0
    n_docs = 0
    with open(out_bin, "wb") as f:
        for text in iter_documents(input_path):
            n_bytes += len(text.encode("utf-8"))
            ids = tok.encode(text).ids
            ids.append(eos_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            n_tokens += int(arr.size)
            n_docs += 1
    usable = (n_tokens - 1) // seq_len * seq_len + 1
    if usable < n_tokens:
        with open(out_bin, "r+b") as f:
            f.truncate(usable * 2)
        n_tokens = usable
    meta = {
        "dtype": "uint16",
        "n_tokens": n_tokens,
        "n_bytes": n_bytes,
        "n_docs": n_docs,
        "seq_len": seq_len,
        "vocab_size": tok.get_vocab_size(),
        "eos_token": EOS_TOKEN,
        "eos_id": eos_id,
        "tokenizer": str(tokenizer_path).replace("\\", "/"),
        "source": str(input_path).replace("\\", "/"),
    }
    out_bin.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_bin


def ensure_tinystories(
    tokenizer_path: Path | None = None,
    train_bin: Path | None = None,
    val_bin: Path | None = None,
    seq_len: int = 512,
    vocab_size: int = 4096,
    max_chars: int = 50_000_000,
    min_frequency: int = 2,
) -> dict[str, Path]:
    root = repo_root()
    tokenizer_path = tokenizer_path or (root / "tokenizer" / "tokenizer.json")
    train_bin = train_bin or (root / "data" / "packed" / "train.bin")
    val_bin = val_bin or (root / "data" / "packed" / "val.bin")
    if tokenizer_path.exists() and train_bin.exists() and val_bin.exists():
        return {"tokenizer": tokenizer_path, "train_bin": train_bin, "val_bin": val_bin}

    train_txt = download_tinystories("train")
    valid_txt = download_tinystories("valid")
    if not tokenizer_path.exists():
        train_bpe(train_txt, tokenizer_path, vocab_size, max_chars, min_frequency)
    if not train_bin.exists():
        pack(train_txt, tokenizer_path, train_bin, seq_len)
    if not val_bin.exists():
        pack(valid_txt, tokenizer_path, val_bin, seq_len)
    return {"tokenizer": tokenizer_path, "train_bin": train_bin, "val_bin": val_bin}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--config", type=str, default=str(repo_root() / "configs" / "tokenizer" / "bpe_4k.yaml"))
    args = p.parse_args()
    cfg = load_yaml(args.config) if Path(args.config).exists() else {}
    ensure_tinystories(
        tokenizer_path=Path(args.tokenizer) if args.tokenizer else None,
        train_bin=Path(args.train_bin) if args.train_bin else None,
        val_bin=Path(args.val_bin) if args.val_bin else None,
        seq_len=args.seq_len,
        vocab_size=int(cfg.get("vocab_size", 4096)),
        max_chars=int(cfg.get("max_chars", 50_000_000)),
        min_frequency=int(cfg.get("min_frequency", 2)),
    )


if __name__ == "__main__":
    main()
