# gpt-from-scratch

A small GPT written from scratch in PyTorch: byte-level BPE tokenizer, transformer, training loop, and a
browser demo that runs the trained model in plain JavaScript.

Results and the live demo will be added once the model is trained.

## Files

| File | What it does |
|---|---|
| `src/tinygpt/tokenizer.py` | Byte-level BPE: training with incremental pair counts, encoding and decoding |
| `src/tinygpt/model.py` | Decoder-only transformer: RMSNorm, causal attention written out by hand, tied embeddings |
| `src/tinygpt/train.py` | AdamW, warmup and cosine decay, gradient clipping, eval and checkpoints. Runs on CPU, CUDA, Apple MPS or AMD on Windows (DirectML) |
| `src/tinygpt/data.py` | Trains the tokenizer and tokenizes the dataset in parallel |
| `src/tinygpt/export.py` | Writes float16 weights plus the tokenizer into one file for the browser |
| `web/gpt.js` | The same model in JavaScript with a KV cache, no dependencies |

Tests check the tokenizer round-trip, causal masking, that the model can overfit a batch, and that the JavaScript model gives the same tokens and logits as PyTorch.
