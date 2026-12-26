"""Train the tokenizer and turn the text files into token arrays (uint16 on disk, read back with memmap)."""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .tokenizer import EOT, Tokenizer

_tok: Tokenizer | None = None


def _init(path: str) -> None:
    global _tok
    _tok = Tokenizer.load(Path(path))


def _encode(chunk: str) -> np.ndarray:
    return np.array(_tok.encode(chunk), dtype=np.uint16)


def chunks(path: Path, size: int = 8 << 20):
    """Pieces of about `size` characters, cut only at story boundaries."""
    buf = ""
    with path.open(encoding="utf-8") as f:
        while block := f.read(size):
            buf += block
            cut = buf.rfind(EOT)
            if cut > 0:
                yield buf[: cut + len(EOT)]
                buf = buf[cut + len(EOT):]
    if buf.strip():
        yield buf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path, help="folder with train.txt and valid.txt")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--sample-mb", type=int, default=100, help="text used to train the tokenizer")
    a = p.parse_args()
    tok_path = a.dir / "tokenizer.json"
    if not tok_path.exists():
        with (a.dir / "train.txt").open(encoding="utf-8") as f:
            Tokenizer.train(f.read(a.sample_mb << 20), a.vocab).save(tok_path)
        print("tokenizer trained", flush=True)
    for split in ("valid", "train"):
        n = 0
        with Pool(max(1, (os.cpu_count() or 2) - 2), _init, (str(tok_path),)) as pool, \
                (a.dir / f"{split}.bin").open("wb") as out:
            for arr in pool.imap(_encode, chunks(a.dir / f"{split}.txt")):
                arr.tofile(out)
                n += len(arr)
        print(split, n, "tokens", flush=True)


if __name__ == "__main__":
    main()
