"""Write a checkpoint for the browser: a small JSON header followed by float16 weights.

File layout: 4-byte little-endian header length, the header (config, merges, tensor table), then the
tensors, each starting on a 4-byte boundary.
"""

import argparse
import json
import struct
from pathlib import Path

import torch

from .tokenizer import Tokenizer


def export(checkpoint: dict, tok: Tokenizer, out: Path) -> None:
    tensors, blobs, offset = [], [], 0
    for name, t in checkpoint["model"].items():
        arr = t.detach().cpu().numpy().astype("<f2")
        tensors.append({"name": name, "shape": list(arr.shape), "offset": offset})
        pad = (-arr.nbytes) % 4
        blobs.append(arr.tobytes() + b"\0" * pad)
        offset += arr.nbytes + pad
    header = json.dumps({"config": checkpoint["config"], "merges": tok.merges, "tensors": tensors}).encode()
    header += b" " * ((-len(header)) % 4)
    with out.open("wb") as f:
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        for b in blobs:
            f.write(b)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("web/model.bin"))
    a = p.parse_args()
    export(torch.load(a.checkpoint, map_location="cpu"), Tokenizer.load(a.tokenizer), a.out)
    print(a.out, f"{a.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

