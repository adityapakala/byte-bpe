"""Tiny byte-level BPE trainer with deterministic merges and lossless decoding."""

from collections import Counter


def merge(tokens, pair, replacement):
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
            result.append(replacement)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result


class ByteBPE:
    def __init__(self, merges=()):
        self.merges = tuple((left, right) for left, right in merges)
        self.vocab = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])

    @classmethod
    def train(cls, documents, max_merges):
        sequences = [list(text.encode("utf-8")) for text in documents]
        merges = []
        for i in range(max_merges):
            counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda key: (-counts[key], key))
            if counts[pair] < 2:
                break
            merges.append(pair)
            sequences = [merge(seq, pair, 256 + i) for seq in sequences]
        return cls(merges)

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        for i, pair in enumerate(self.merges):
            tokens = merge(tokens, pair, 256 + i)
        return tokens

    def decode(self, tokens):
        return b"".join(self.vocab[token] for token in tokens).decode("utf-8")
