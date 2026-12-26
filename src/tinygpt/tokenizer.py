"""Byte-level BPE, written from scratch: training, encoding and decoding."""

import heapq
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

# Words keep their leading space, like GPT-2. Plain `re` has no \p{L}, so letters are ASCII and anything
# else falls through to byte-level pieces. web/gpt.js uses the same pattern.
PATTERN = r""" ?[A-Za-z]+(?:'[a-z]+)?| ?\d| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+"""
SPLIT = re.compile(PATTERN)
EOT = "<|endoftext|>"


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, j = [], 0
    while j < len(ids):
        if j + 1 < len(ids) and ids[j] == pair[0] and ids[j + 1] == pair[1]:
            out.append(new)
            j += 2
        else:
            out.append(ids[j])
            j += 1
    return out


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = merges
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.eot = len(self.vocab)  # the last id
        self.cache: dict[str, list[int]] = {}

    @property
    def size(self) -> int:
        return self.eot + 1

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "Tokenizer":
        """Merge the most frequent adjacent pair until the vocabulary is full (one id is kept for EOT).

        Pair counts are updated incrementally and a heap with lazy deletion finds the best pair, so each
        merge only touches the words that contain it.
        """
        counts = Counter(w for story in text.split(EOT) for w in SPLIT.findall(story))
        words = [list(w.encode()) for w in counts]
        freq = list(counts.values())
        pairs: Counter = Counter()
        where: defaultdict = defaultdict(set)
        for i, w in enumerate(words):
            for p in pairwise(w):
                pairs[p] += freq[i]
                where[p].add(i)
        heap = [(-n, p) for p, n in pairs.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while len(merges) < vocab_size - 257 and heap:
            n, best = heapq.heappop(heap)
            if -n != pairs.get(best, 0):
                continue  # stale heap entry
            if -n < 2:
                break  # nothing left worth merging
            new = 256 + len(merges)
            merges.append(best)
            changed = set()
            for i in where.pop(best):
                w = words[i]
                for p in pairwise(w):
                    pairs[p] -= freq[i]
                    changed.add(p)
                words[i] = w = _merge(w, best, new)
                for p in pairwise(w):
                    pairs[p] += freq[i]
                    where[p].add(i)
                    changed.add(p)
            for p in changed:
                if pairs[p] > 0:
                    heapq.heappush(heap, (-pairs[p], p))
                else:
                    del pairs[p]
            pairs.pop(best, None)
        return cls(merges)

    def _word(self, word: str) -> list[int]:
        if (hit := self.cache.get(word)) is not None:
            return hit
        ids = list(word.encode())
        while len(ids) > 1:
            pair = min(pairwise(ids), key=lambda p: self.ranks.get(p, 1 << 30))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, 256 + self.ranks[pair])
        if len(self.cache) < 500_000:
            self.cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for k, story in enumerate(text.split(EOT)):
            if k:
                out.append(self.eot)
            for w in SPLIT.findall(story):
                out.extend(self._word(w))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(EOT.encode() if i == self.eot else self.vocab[i] for i in ids).decode("utf-8", "replace")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"pattern": PATTERN, "eot": EOT, "merges": self.merges}))

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        return cls([tuple(m) for m in json.loads(Path(path).read_text())["merges"]])
