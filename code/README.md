# MicroLLM

Llama-style decoder, 4.98M params, TinyStories V2. Inference uses `DireDreadlord/LlamaStories-5M`.

```text
pip install -e .
python -m train.prepare
python -m train.train --config configs/train/default.yaml
python -m eval.benchmark --ckpt checkpoints/best
python -m infer.generate
```

`PROMPT` is set in `infer/generate.py`.
