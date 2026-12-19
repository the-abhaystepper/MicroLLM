from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "DireDreadlord/LlamaStories-5M"
PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_P = 0.9
TOP_K = 40


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    inputs = tok(PROMPT, return_tensors="pt").to(device)
    sample = TEMPERATURE > 0
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=sample,
            temperature=TEMPERATURE if sample else None,
            top_p=TOP_P if sample else None,
            top_k=TOP_K if sample else None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
