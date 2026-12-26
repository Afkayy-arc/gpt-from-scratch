# gpt-from-scratch

A small GPT where every part is written by hand: a byte-level BPE tokenizer, a transformer in PyTorch, the training loop, and a JavaScript engine that runs the trained model in your browser.

**[Try the demo](https://afkayy-arc.github.io/gpt-from-scratch/)**: it runs on your CPU, and nothing is sent to a server.

## Results

| | |
|---|---|
| Parameters | 12.3M (6 layers, 6 heads, 384 dimensions, 256-token context) |
| Tokenizer | byte-level BPE, 4,096 tokens, trained on 100 MB of text |
| Data | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) V2: 556M tokens |
| Training | 20,000 steps × 8,192 tokens = 164M tokens, 73 minutes on an AMD RX 6900 XT (DirectML), about 37k tokens/s |
| Validation loss | 8.35 at the start (ln 4096 = 8.32, a uniform guess) → **1.42** |
| Browser speed | about 87 tokens/s in Chrome, plain JavaScript on one CPU core |

A first run on an Apple M5 GPU (MPS, about 21k tokens/s) was cut off by a power cut at step 6,500, at loss 1.69. Up to that step, the two runs' curves agree within 0.01. The run below is the complete one.

| Step | Tokens seen | Validation loss |
|---|---|---|
| 0 | 0 | 8.35 |
| 500 | 4M | 2.90 |
| 1,000 | 8M | 2.32 |
| 2,000 | 16M | 2.00 |
| 4,000 | 33M | 1.79 |
| 6,500 | 53M | 1.68 |
| 10,000 | 82M | 1.58 |
| 15,000 | 123M | 1.47 |
| 20,000 | 164M | 1.42 |

The full log is in [`results/training-log.jsonl`](results/training-log.jsonl).

### A sample

Prompt *"Once upon a time"*, temperature 0.8, seed 3:

> Once upon a time, there was a small house. In the house, there was a tiny room. The house had a big window. A little boy named Tim lived in the house with his mom and dad.
> One day, Tim's mom said, "Tim, please shut the door." Tim tried to shut the window, but he was too sleepy. He said, "Mom, I want to play outside." […]
> When Tim's tummy was all better, he went outside to play. He saw his friend, Lucy. Lucy said, "Tim, let's play together. I have a surprise for you." Tim was very excited and they played all day.

The grammar and story shape hold up. The logic still slips now and then (asked to shut the door, Tim shuts the window), which is expected from a 12M-parameter model.

## How it's built

| File | What it does |
|---|---|
| `src/tinygpt/tokenizer.py` | Byte-level BPE: training with incremental pair counts and a lazy heap, encoding and decoding |
| `src/tinygpt/model.py` | Decoder-only transformer: RMSNorm, causal attention written out by hand, tied embeddings |
| `src/tinygpt/train.py` | AdamW, warmup and cosine decay, gradient clipping, eval and checkpoints. Runs on CPU, CUDA, Apple MPS or AMD on Windows (DirectML) |
| `src/tinygpt/data.py` | Trains the tokenizer and tokenizes the dataset in parallel |
| `src/tinygpt/export.py` | Writes float16 weights plus the tokenizer into one 24.6 MB file |
| `web/gpt.js` | The same model in JavaScript with a KV cache, no dependencies |

[DESIGN.md](DESIGN.md) explains each part and why it's built that way.

Tests check the tokenizer round-trip, causal masking, that the model can overfit a batch, and that the JavaScript model gives the same tokens and logits as PyTorch.

## Run it

```sh
uv sync
# put TinyStoriesV2-GPT4-train.txt and -valid.txt in data/ as train.txt and valid.txt
uv run python -m tinygpt.data data
uv run python -m tinygpt.train data --device mps --steps 20000   # or cuda, cpu, dml
uv run python -m tinygpt.sample runs/default/best.pt --tokenizer data/tokenizer.json
uv run python -m tinygpt.export runs/default/best.pt --tokenizer data/tokenizer.json
```
