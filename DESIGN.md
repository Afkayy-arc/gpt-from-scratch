# How tinygpt works

A walkthrough of each part and the reasons behind it, so the code can be explained line by line.

## 1. Tokenizer (`tokenizer.py`)

Byte-level BPE, the scheme GPT-2 uses. Text is first split into pieces with a regular expression, keeping a word's leading space (`" dog"`), so merges never cross word boundaries. Each piece starts as its UTF-8 bytes, so any text can be encoded and nothing is ever out of vocabulary.

**Training** repeatedly merges the most frequent adjacent pair into a new token. Recounting every pair after every merge costs O(words × merges). Instead:

- pair counts are kept in a `Counter` and only adjusted for the words that contain the merged pair (`where[pair]` indexes those words);
- the best pair comes from a heap with lazy deletion: stale entries are skipped when popped instead of being removed.

Training 3,839 merges on 100 MB of text takes under 20 seconds. `<|endoftext|>` is a reserved id that is never split, and it marks story boundaries.

**Encoding** applies merges in the order they were learned (lowest rank first) inside each piece, with a cache per piece. TinyStories reuses a small vocabulary, so almost every piece is a cache hit. Tokenizing 2.1 GB into 556M tokens across 10 processes took under a minute.

Tests: exact round-trip on Unicode, emoji, tabs and repeated spaces; the textbook `aaabdaaabac` example gives the merges `aa`, `ab`, `aaab`.

## 2. Model (`model.py`)

A decoder-only transformer: token plus learned position embeddings, then *N* pre-norm blocks, a final norm, and output logits that reuse the token embedding matrix (weight tying, which saves 1.6M parameters here).

Each block:

```
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))        # Linear(d, 4d) -> GELU -> Linear(4d, d)
```

- **Pre-norm** keeps gradients well-behaved without learning-rate tricks.
- **RMSNorm** is LayerNorm without mean subtraction or bias: cheaper, and it works as well in practice (Llama uses it).
- **Attention is written out by hand**: `softmax(QKᵀ/√d + mask) V`. Fused kernels such as `scaled_dot_product_attention` aren't available on every backend; this runs on CPU, CUDA, Apple MPS and AMD through DirectML. The causal mask adds −10⁴ rather than −∞, so a fully masked row can never produce NaN.
- **Initialisation** follows GPT-2: normal(0, 0.02), and the two layers that write into the residual stream are scaled by 1/√(2N) so the stream's variance doesn't grow with depth.

At initialisation the loss is 8.35, almost exactly ln(4096) = 8.32: the model starts out guessing uniformly, which confirms the initialisation is sane.

Tests: changing future tokens doesn't change earlier logits (causality), and the model can memorise a small batch (the gradients flow).

## 3. Training (`train.py`)

- **Data**: token arrays on disk as `uint16`, read with `np.memmap`, so 1.1 GB never has to fit in RAM. Batches are random windows.
- **AdamW** with β₂ = 0.95 and weight decay 0.1 on matrices only, not on norm gains.
- **Learning rate**: linear warmup for 500 steps, then cosine decay to 10% of the peak.
- **Gradient clipping** at norm 1.0.
- **Evaluation** uses the same fixed validation batches every time, so curves are comparable, and keeps the best checkpoint.

## 4. Running in the browser (`export.py`, `web/gpt.js`)

`export.py` writes one file: a JSON header (config, BPE merges, tensor offsets) followed by float16 weights, which halves the download. `gpt.js` re-implements the tokenizer and the forward pass in plain JavaScript with no libraries:

- A **KV cache** stores each layer's keys and values, so every new token costs one pass over the weights rather than reprocessing the whole prompt.
- Sampling uses temperature and top-k.
- `TextDecoder` in streaming mode joins multi-byte characters that are split across tokens.

A test exports a random model and checks that `gpt.js` gives the same tokens and logits as PyTorch, within float rounding. Without that test, a silent bug such as a transposed matrix would just produce worse text and would be hard to notice.
