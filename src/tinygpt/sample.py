import argparse
from pathlib import Path

import torch

from .model import GPT
from .tokenizer import EOT, Tokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--tokens", type=int, default=250)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    tok = Tokenizer.load(a.tokenizer)
    model = GPT.from_checkpoint(torch.load(a.checkpoint, map_location="cpu")).eval()
    out = model.generate(torch.tensor([[tok.eot, *tok.encode(a.prompt)]]), a.tokens, a.temperature, stop=tok.eot)
    print(tok.decode(out[0, 1:].tolist()).replace(EOT, ""))


if __name__ == "__main__":
    main()
