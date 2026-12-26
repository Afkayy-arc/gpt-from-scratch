"""Training loop: AdamW, warmup then cosine decay, gradient clipping, periodic eval and checkpoints."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .model import GPT, Config


def device(name: str):
    if name == "dml":
        import torch_directml

        return torch_directml.device()
    return torch.device(name)


def batches(path: Path, batch: int, context: int, dev, seed: int):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    rng = np.random.default_rng(seed)
    while True:
        starts = rng.integers(0, len(data) - context - 1, batch)
        x = np.stack([data[s: s + context + 1] for s in starts]).astype(np.int64)
        yield torch.from_numpy(x[:, :-1]).to(dev), torch.from_numpy(x[:, 1:]).to(dev)


def lr_at(step: int, steps: int, peak: float, warmup: int) -> float:
    """Linear warmup, then cosine decay to 10% of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(model: GPT, path: Path, batch: int, dev, n: int = 20) -> float:
    model.eval()
    it = batches(path, batch, model.config.context, dev, seed=1234)  # the same batches every time
    loss = sum(model(*next(it))[1].item() for _ in range(n)) / n
    model.train()
    return loss


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, help="folder from tinygpt.data")
    p.add_argument("--out", type=Path, default=Path("runs/default"))
    p.add_argument("--device", default="cpu", help="cpu, mps, cuda or dml (DirectML, for AMD on Windows)")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=500)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dev = device(a.device)
    vocab = len(json.loads((a.data / "tokenizer.json").read_text())["merges"]) + 257
    model = GPT(Config(vocab, a.context, a.dim, a.layers, a.heads)).to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]  # no weight decay on norm gains
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), foreach=False)
    print(f"{model.params() / 1e6:.2f}M parameters on {a.device}", flush=True)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    train = batches(a.data / "train.bin", a.batch, a.context, dev, seed=0)
    start, best, done = time.time(), float("inf"), 0
    with (a.out / "log.jsonl").open("w") as log:
        for step in range(a.steps + 1):
            if step % a.eval_every == 0 or step == a.steps:
                val = evaluate(model, a.data / "valid.bin", a.batch, dev)
                secs = time.time() - start
                rec = {"step": step, "tokens": step * a.batch * a.context, "val_loss": round(val, 4),
                       "minutes": round(secs / 60, 1), "tok_per_s": round(done / max(secs, 1e-9))}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if val < best:
                    best = val
                    torch.save({**model.checkpoint(), "step": step, "val_loss": val}, a.out / "best.pt")
            if step == a.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
            x, y = next(train)
            loss = model(x, y)[1]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            done += x.numel()


if __name__ == "__main__":
    main()
