"""Tests for Station 3. Run: python test_torchtpu_hbm_indexer.py"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torchtpu_hbm_indexer as X


def build(use_torch=True):
    ix = X.TorchTPUHBMIndexer(use_torch=use_torch)
    for k, v in X.CORPUS.items():
        ix.add(k, v)
    return ix.build()


@unittest.skipIf(X.torch is None, "torch not installed")
class TestTorchPath(unittest.TestCase):
    def test_tensors_are_bfloat16_and_shaped(self):
        ix = build()
        self.assertEqual(ix.doc_t.dtype, X.torch.bfloat16)
        self.assertEqual(tuple(ix.doc_t.shape), (len(X.CORPUS), ix.M, ix.dim))
        self.assertEqual(ix.mask_t.dtype, X.torch.bool)

    def test_matches_pure_python_ranking(self):
        a, b = build(True), build(False)
        for q in ("neutrino events Kamiokande", "Sanduleak progenitor exploded SN 1987A", "index on the TPU"):
            ta, tb = a.search(q, k=3), b.search(q, k=3)
            self.assertEqual([h.doc_id for h in ta], [h.doc_id for h in tb])
            for x, y in zip(ta, tb):
                self.assertAlmostEqual(x.maxsim, y.maxsim, delta=0.03)      # bfloat16 rounding

    def test_padding_never_wins(self):
        ix = X.TorchTPUHBMIndexer(max_doc_tokens=8)
        ix.add("short", "neutrino"); ix.add("other", "pasta soup salad menu")
        ix.build()
        d, m = ix.scores("neutrino")
        self.assertAlmostEqual(m[0], 1.0, delta=0.02)
        self.assertLess(m[1], 0.5)

    def test_empty_doc_scores_zero(self):
        ix = X.TorchTPUHBMIndexer(); ix.add("e", "the of and"); ix.add("f", "neutrino"); ix.build()
        self.assertEqual(ix.scores("neutrino")[1][0], 0.0)


class TestIndexer(unittest.TestCase):
    def test_relevant_doc_first(self):
        ix = build()
        self.assertEqual(ix.search("neutrino events Kamiokande", k=1)[0].doc_id, "N1")
        self.assertEqual(ix.search("where is the index kept on the TPU", k=1)[0].doc_id, "H2")

    def test_prefilter_limits_candidates(self):
        self.assertLessEqual(len(build().search("star", k=10, prefilter=2)), 2)

    def test_memory_bf16_half_of_f32(self):
        m = build().hbm_bytes()
        self.assertLess(m["bfloat16"], m["float32"] * 0.55)

    def test_errors(self):
        with self.assertRaises(ValueError):
            X.TorchTPUHBMIndexer().build()
        ix = X.TorchTPUHBMIndexer(); ix.add("a", "x y")
        with self.assertRaises(ValueError):
            ix.add("a", "z")

    def test_empty_query(self):
        d, m = build().scores("the of and")
        self.assertTrue(all(v == 0 for v in d + m))

    def test_vectors_unit_and_deterministic(self):
        v = X.token_vector("sanduleak", 64)
        self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=6)
        self.assertEqual(v, X.token_vector("sanduleak", 64))


class TestResolver(unittest.TestCase):
    def setUp(self):
        self.r = X.EpistemicContradictionResolver()
        self.cat = X.Claim("S", "status", "intact", "catalog", 1978)
        self.tel = X.Claim("S", "status", "exploded", "relay_telemetry", 1990, valid_from=1987)

    def test_succession_with_timeline(self):
        res = self.r.resolve([self.cat, self.tel])
        self.assertEqual((res.method, res.answer), ("SUCCESSION", "exploded"))
        self.assertEqual(res.status_at(1980), "intact")
        self.assertEqual(res.status_at(2000), "exploded")
        self.assertIsNone(res.status_at(1900))

    def test_order_of_input_irrelevant(self):
        self.assertEqual(self.r.resolve([self.tel, self.cat]).answer, "exploded")

    def test_low_reliability_late_forum_does_not_flip(self):
        forum = X.Claim("S", "status", "intact", "forum", 2015, valid_from=2015)
        res = self.r.resolve([self.cat, self.tel, forum])
        self.assertEqual(res.answer, "exploded")
        self.assertEqual(res.method, "WEIGHTED_VOTE")
        self.assertTrue(res.rejected)

    def test_contested_when_weights_close(self):
        a = X.Claim("S", "x", "A", "peer_reviewed", 2020, valid_from=2000)
        b = X.Claim("S", "x", "B", "peer_reviewed", 2019, valid_from=2000)
        self.assertEqual(self.r.resolve([a, b]).method, "CONTESTED")

    def test_agree_and_single(self):
        self.assertEqual(self.r.resolve([self.cat]).method, "SINGLE")
        self.assertEqual(self.r.resolve([self.cat, X.Claim("S", "status", "Intact", "news", 1980)]).method, "AGREE")

    def test_recency_weight_decays(self):
        old = X.Claim("S", "a", "v", "catalog", 1950); new = X.Claim("S", "a", "v", "catalog", 2025)
        self.assertLess(self.r.weight(old), self.r.weight(new))

    def test_mixed_pairs_rejected(self):
        with self.assertRaises(ValueError):
            self.r.resolve([self.cat, X.Claim("S", "other", "v", "catalog", 1990)])
        with self.assertRaises(ValueError):
            self.r.resolve([])


if __name__ == "__main__":
    unittest.main()
