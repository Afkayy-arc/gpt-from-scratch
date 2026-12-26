import json
import math
import subprocess
from pathlib import Path

import pytest
import torch

from tinygpt.export import export
from tinygpt.model import GPT, Config
from tinygpt.tokenizer import EOT, Tokenizer
from tinygpt.train import lr_at

TEXT = ("Once upon a time, there was a little dog named Max. Max liked to run in the park! "
        "One day, Max saw a big red ball. \"Can I play?\" he asked. 3 cats said yes. "
        f"{EOT}Lily had a café. She sold 12 cakes — and smiled.\n\nThe end.{EOT}") * 20
TRICKY = ["Hello  world!\n\n  Tabs\tand é ü 中文 🙂", "don't won't Tom's", "", "   ", "a<|endoftext|>b"]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(TEXT, 400)


def test_roundtrip(tok):
    for s in [TEXT, *TRICKY]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress_and_follow_frequency(tok):
    assert len(tok.encode(TEXT)) < len(TEXT.encode()) / 3
    assert tok.vocab[256 + 0] in {b" t", b"e ", b" a", b"Ma", b"ax", b"he", b" M"}  # a very frequent pair
    assert tok.encode(EOT) == [tok.eot]


def test_bpe_on_a_known_example():
    # "aaabdaaabac": the textbook BPE example, with no spaces so it is one word.
    t = Tokenizer.train("aaabdaaabac " * 3, 260)
    assert [t.vocab[i] for i in range(256, 259)] == [b"aa", b"ab", b"aaab"]


def test_loss_starts_near_uniform_and_overfits():
    torch.manual_seed(0)
    m = GPT(Config(vocab=64, context=16, dim=32, layers=2, heads=4))
    x = torch.randint(0, 64, (4, 16))
    y = torch.roll(x, -1, 1)
    first = m(x, y)[1].item()
    assert abs(first - math.log(64)) < 0.3
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(200):
        loss = m(x, y)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_attention_is_causal():
    torch.manual_seed(0)
    m = GPT(Config(vocab=50, context=12, dim=24, layers=2, heads=3)).eval()
    a = torch.randint(0, 50, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 50
    assert torch.allclose(m(a)[0][0, :8], m(b)[0][0, :8], atol=1e-5)


def test_lr_schedule():
    assert lr_at(0, 1000, 1.0, 100) == pytest.approx(0.01)
    assert lr_at(99, 1000, 1.0, 100) == pytest.approx(1.0)
    assert lr_at(1000, 1000, 1.0, 100) == pytest.approx(0.1)
    assert lr_at(5000, 1000, 1.0, 100) == pytest.approx(0.1)


def test_browser_model_matches_pytorch(tok, tmp_path: Path):
    """web/gpt.js must give the same tokens and logits as PyTorch (weights rounded to float16 in both)."""
    torch.manual_seed(1)
    m = GPT(Config(vocab=tok.size, context=32, dim=48, layers=2, heads=4)).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.3).copy_(p.half().float())
    export(m.checkpoint(), tok, tmp_path / "m.bin")
    ids = [tok.eot, *tok.encode("Max saw a big ball.")]
    texts = [t for t in TRICKY if EOT not in t] + [TEXT.split(EOT)[0]]  # the browser never encodes EOT
    out = subprocess.run(["node", str(Path(__file__).with_name("js_check.mjs")), str(tmp_path / "m.bin"),
                          json.dumps({"texts": texts, "ids": ids})],
                         check=True, capture_output=True, text=True).stdout
    js = json.loads(out)
    assert js["encoded"] == [tok.encode(t) for t in texts]
    with torch.no_grad():
        want = m(torch.tensor([ids]))[0][0, -1]
    assert torch.allclose(torch.tensor(js["logits"]), want, atol=2e-3, rtol=1e-3)
