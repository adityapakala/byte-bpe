"""Compare vocabulary budgets on two held-out synthetic domains."""

import json

from tokenizer import ByteBPE

TRAIN = [
    f"worker {i} completed a request and published its status to the queue"
    for i in range(40)
]
TEST = {
    "same_domain": [f"worker {i} completed a request and published its status to the queue"
                    for i in range(50, 70)],
    "shifted_domain": ["తెలుగు text", "café ☕", "分析模型", "Δ latency",
                       "cafe\u0301", "🔬🧪", "", "line 1\nline 2"],
}


def run():
    results = {}
    for budget in (0, 16, 48):
        fitted = ByteBPE.train(TRAIN, budget)
        model = ByteBPE(json.loads(json.dumps(fitted.merges)))
        summary = {}
        for domain, texts in TEST.items():
            encoded = [model.encode(text) for text in texts]
            if [model.decode(ids) for ids in encoded] != texts:
                raise RuntimeError(f"Round trip failed for {domain}")
            summary[domain] = {"utf8_bytes": sum(len(t.encode("utf-8")) for t in texts),
                               "tokens": sum(map(len, encoded))}
        results[str(budget)] = {"vocabulary": len(model.vocab), "domains": summary}
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
