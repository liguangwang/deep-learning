"""Run a bounded, local feedback loop. Candidates are configurations only."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import random
import re

import numpy as np

from data import BANDS, STAGES, TOPICS, dataset, training_rows


K = 5


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class FrozenEncoder:
    """48 independent topic phrases train a 24-unit tanh MLP with softmax CE."""

    def __init__(self, seed):
        rows = list(training_rows())
        self.vocab = {w: i for i, w in enumerate(sorted({w for text, _ in rows for w in tokens(text)}))}
        x = self.vectorize([text for text, _ in rows])
        y = np.eye(len(TOPICS))[[label for _, label in rows]]
        rng = np.random.default_rng(seed)
        w1 = rng.normal(0, .15, (len(self.vocab), 24))
        w2 = rng.normal(0, .15, (24, len(TOPICS)))
        b1, b2 = np.zeros(24), np.zeros(len(TOPICS))
        self.loss = []
        for step in range(250):
            hidden = np.tanh(x @ w1 + b1)
            prob = self.softmax(hidden @ w2 + b2)
            if step in (0, 249):
                self.loss.append(float(-np.sum(y * np.log(np.maximum(prob, 1e-15))) / len(x)))
            delta = (prob - y) / len(x)
            hidden_delta = (delta @ w2.T) * (1 - hidden**2)
            w2 -= .7 * (hidden.T @ delta)
            b2 -= .7 * delta.sum(axis=0)
            w1 -= .7 * (x.T @ hidden_delta)
            b1 -= .7 * hidden_delta.sum(axis=0)
        self.weights = (w1, b1, w2, b2)
        for array in self.weights:
            array.flags.writeable = False

    def vectorize(self, texts):
        x = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for w in tokens(text):
                if w in self.vocab:
                    x[i, self.vocab[w]] = 1
        return x

    @staticmethod
    def softmax(logits):
        v = np.exp(logits - logits.max(axis=1, keepdims=True))
        return v / v.sum(axis=1, keepdims=True)

    def predict(self, texts):
        w1, b1, w2, b2 = self.weights
        return self.softmax(np.tanh(self.vectorize(texts) @ w1 + b1) @ w2 + b2)

    def digest(self):
        return hashlib.sha256(b"".join(w.astype("<f8").tobytes() for w in self.weights)).hexdigest()


@dataclass(frozen=True)
class Config:
    semantic: int = 0
    band: int = 0
    stage: int = 0


INITIAL = Config()
LEVELS = {"semantic": (0, 1, 2, 3, 4), "band": (0, 1, 2, 3), "stage": (0, 1, 2, 3)}
PRIORITY = (0, .15, .55, math.inf)


def neighbors(parent):
    for field, levels in LEVELS.items():
        at = levels.index(getattr(parent, field))
        for new in (at - 1, at + 1):
            if 0 <= new < len(levels):
                yield replace(parent, **{field: levels[new]})


def detect(text, aliases):
    found = [i for i, group in enumerate(aliases) if set(group[:3]).intersection(text)]
    return found[0] if len(found) == 1 else None


class Retriever:
    def __init__(self, corpus, encoder):
        self.corpus, self.encoder = corpus, encoder
        self.counts = [Counter(tokens(r.text)) for r in corpus]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_len = sum(self.lengths) / len(corpus)
        self.df = Counter(w for counts in self.counts for w in counts)
        self.features = {}

    def prepare(self, queries):
        prob = self.encoder.predict([q.text for q in queries])
        for q, topic_p in zip(queries, prob):
            words = set(tokens(q.text))
            raw = []
            for counts, length in zip(self.counts, self.lengths):
                denominator = 1.2 * (.25 + .75 * length / self.avg_len)
                raw.append(sum(math.log1p((len(self.corpus) - self.df[w] + .5) / (self.df[w] + .5))
                               * 2.2 * counts[w] / (counts[w] + denominator)
                               for w in sorted(words.intersection(counts))))
            scale = max(raw) or 1.0
            self.features[q.id] = ([v / scale for v in raw], topic_p,
                                   detect(words, BANDS), detect(words, STAGES))

    def rank(self, query, option):
        lex, topics, band, stage = self.features[query.id]
        alpha = .2 * option.semantic
        scored = []
        for v, rule in zip(lex, self.corpus):
            if band is not None and rule.band != band:
                v_penalty = PRIORITY[option.band]
            else:
                v_penalty = 0
            if stage is not None and rule.stage != stage:
                s_penalty = PRIORITY[option.stage]
            else:
                s_penalty = 0
            if math.isinf(v_penalty + s_penalty):
                continue
            score = (1 - alpha) * v + alpha * topics[rule.topic] - v_penalty - s_penalty
            scored.append((-round(float(score), 10), rule.id))
        return [key for _, key in sorted(scored)[:K]]


def measure(engine, queries, config):
    ranks = {}
    for q in queries:
        choices = engine.rank(q, config)
        ranks[q.id] = choices.index(q.gold) + 1 if q.gold in choices else 0
    score = sum((Fraction(1, k) if k else 0 for k in ranks.values()), Fraction(0)) / len(ranks)
    return score, ranks


def freeze_search(engine, feedback, max_rounds):
    parent = INITIAL
    initial_score, _ = measure(engine, feedback, parent)
    cache = {parent: initial_score}
    history = []
    reason = "round_limit"
    for cycle in range(1, max_rounds + 1):
        candidates = list(neighbors(parent))
        details = []
        for candidate in candidates:
            cached = candidate in cache
            if not cached:
                cache[candidate] = measure(engine, feedback, candidate)[0]
            details.append({"config": asdict(candidate), "mrr": float(cache[candidate]),
                            "mrr_exact": str(cache[candidate]), "cache_hit": cached})
        best = max(candidates, key=cache.get)
        accepted = cache[best] > cache[parent]
        history.append({"round": cycle, "parent": asdict(parent), "parent_mrr": float(cache[parent]),
                        "candidates": details, "accepted": accepted,
                        "kept": asdict(best if accepted else parent),
                        "kept_mrr": float(cache[best if accepted else parent])})
        if not accepted:
            reason = "no_strict_improvement"
            break
        parent = best
    return parent, history, len(cache) - 1, reason


def random_search(engine, feedback, budget, seed):
    values = [Config(*v) for v in product(*LEVELS.values()) if Config(*v) != INITIAL]
    chosen = random.Random(seed).sample(values, budget)
    return max([INITIAL, *chosen], key=lambda option: measure(engine, feedback, option)[0])


def summarize(score, ranks):
    ranks = list(ranks.values())
    return {"n": len(ranks), "mrr_at_5": round(float(score), 6),
            "recall_at_5": round(sum(k > 0 for k in ranks) / len(ranks), 6),
            "hit_at_1": round(ranks.count(1) / len(ranks), 6)}


def run(output, seed, rounds):
    corpus, feedback, test, stress = dataset()
    split_targets = [{q.gold for q in s} for s in (feedback, test, stress)]
    assert all(not a.intersection(b) for i, a in enumerate(split_targets) for b in split_targets[:i])
    encoder = FrozenEncoder(seed)
    before = encoder.digest()
    engine = Retriever(corpus, encoder)
    engine.prepare(feedback)
    best, history, budget, reason = freeze_search(engine, feedback, rounds)
    options = {"fixed_bm25": INITIAL, "semantic_only": replace(INITIAL, semantic=best.semantic),
               "conditions_only": replace(best, semantic=0), "feedback_loop": best}
    options.update({f"random_{i}": random_search(engine, feedback, budget, i) for i in range(5)})
    # The holdouts are not prepared or passed to any selection function above.
    engine.prepare(test + stress)
    groups = {"feedback": feedback, "test": test, "stress": stress,
              "stress_distractor": [q for q in stress if q.group == "distractor"],
              "stress_unknown": [q for q in stress if q.group == "unknown_alias"]}
    scores, observations = {}, []
    for name, config in options.items():
        scores[name] = {"config": asdict(config)}
        for split, qs in groups.items():
            score, ranks = measure(engine, qs, config)
            scores[name][split] = summarize(score, ranks)
            if split in ("feedback", "test", "stress"):
                for q in qs:
                    observations.append((name, split, q.id, q.group, q.text, q.gold, ranks[q.id],
                                         " ".join(engine.rank(q, config))))
    assert before == encoder.digest()
    result = {"seed": seed, "round_limit": rounds, "stop": reason, "candidate_budget": budget,
              "encoder_hash": before, "encoder_loss": [round(x, 6) for x in encoder.loss],
              "corpus_count": len(corpus), "counts": {g: len(q) for g, q in groups.items()},
              "scores": scores}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "trace.jsonl").open("w", encoding="utf-8", newline="\n") as fp:
        for record in history:
            fp.write(json.dumps(record) + "\n")
    with (output / "ranks.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(("method", "split", "query_id", "group", "query", "gold", "rank", "top5"))
        writer.writerows(observations)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    print(json.dumps(run(args.out, args.seed, args.rounds), indent=2))
