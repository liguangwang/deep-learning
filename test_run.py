import json
import tempfile
import unittest
from pathlib import Path

from data import dataset
from run import Config, FrozenEncoder, INITIAL, Retriever, freeze_search, measure, neighbors, run


class LoopTest(unittest.TestCase):
    def test_disjoint_targets(self):
        corpus, feedback, test, stress = dataset()
        self.assertEqual(len({r.id for r in corpus}), 72)
        a, b, c = [{q.gold for q in batch} for batch in (feedback, test, stress)]
        self.assertEqual([len(a), len(b), len(c)], [24, 24, 24])
        self.assertFalse((a & b) | (a & c) | (b & c))

    def test_loop_inherits_and_rejects(self):
        corpus, feedback, test, _ = dataset()
        enc = FrozenEncoder(17)
        digest = enc.digest()
        ranker = Retriever(corpus, enc)
        ranker.prepare(feedback)
        best, history, budget, stop = freeze_search(ranker, feedback, 12)
        self.assertEqual(set(ranker.features), {q.id for q in feedback})
        self.assertEqual((best, budget, stop), (Config(0, 1, 1), 9, "no_strict_improvement"))
        parent = INITIAL
        for row in history:
            self.assertEqual(Config(**row["parent"]), parent)
            self.assertEqual({Config(**d["config"]) for d in row["candidates"]}, set(neighbors(parent)))
            chosen = Config(**row["kept"])
            if row["accepted"]:
                self.assertIn(chosen, set(neighbors(parent)))
                self.assertGreater(row["kept_mrr"], row["parent_mrr"])
            else:
                self.assertEqual(chosen, parent)
            parent = chosen
        self.assertEqual([r["accepted"] for r in history], [True, True, False])
        ranker.prepare(test)
        self.assertGreater(measure(ranker, test, best)[0], measure(ranker, test, INITIAL)[0])
        self.assertEqual(digest, enc.digest())

    def test_repeatability_and_unknown_alias(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            x, y = Path(a), Path(b)
            run(x, seed=17, rounds=12)
            run(y, seed=17, rounds=12)
            for file in ("summary.json", "trace.jsonl", "ranks.csv"):
                self.assertEqual((x / file).read_bytes(), (y / file).read_bytes())
            s = json.loads((x / "summary.json").read_text())
            before, after = [s["scores"][k]["stress_unknown"] for k in ("fixed_bm25", "feedback_loop")]
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
