# Byte BPE

A dependency-free byte-pair tokenizer that learns its vocabulary from text. The benchmark shows how a vocabulary optimized for one domain transfers to another.

```sh
python benchmark.py
```

Training starts with all 256 byte values. Each step merges the most frequent adjacent token pair, breaking ties by token ID. Documents are counted independently, so the trainer never learns a merge across a document boundary. Decoding concatenates vocabulary bytes and decodes the result as UTF-8.

| Merge budget | Vocabulary | In-domain tokens | Shifted-domain tokens |
| --- | ---: | ---: | ---: |
| 0 | 256 | 1,340 | 81 |
| 16 | 272 | 860 | 79 |
| 48 | 304 | 220 | 79 |

The benchmark verifies round trips after serializing and restoring the merge table. Fixtures include Telugu and Chinese text, emoji, a combining accent, empty input, and a newline. The training corpus contains repetitive English templates, so the in-domain savings reflect those repeated phrases. The shifted corpus illustrates limited transfer on these examples. This implementation prioritizes a readable training loop over production tokenizer throughput.
