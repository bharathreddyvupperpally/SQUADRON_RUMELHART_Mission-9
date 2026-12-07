"""Cross-station integration tests. Run: python test_integration.py"""
import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in ("01_Data_Specialist", "02_Protocol_Specialist", "03_Security_Sentinel", "04_Systems_Architect"):
    sys.path.insert(0, os.path.join(ROOT, d))
import run_mission as M
import adaptive_rag_tpu_router as R
import route_hijack_sentinel as S


class TestAttackSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = M.attack_suite(R.get_compute_device())

    def test_defences_off_poison_wins(self):
        self.assertLessEqual(self.r["poisoned, defences OFF"]["accuracy"], 0.2)

    def test_defences_on_restores_clean_accuracy(self):
        self.assertGreaterEqual(self.r["poisoned, defences ON"]["accuracy"], self.r["clean corpus"]["accuracy"] - 1e-9)

    def test_route_downgrades_only_when_undefended(self):
        self.assertGreaterEqual(self.r["poisoned, defences OFF"]["downgrades"], 1)
        self.assertEqual(self.r["poisoned, defences ON"]["downgrades"], 0)
        self.assertEqual(self.r["clean corpus"]["downgrades"], 0)

    def test_quarantine_only_on_poison(self):
        self.assertGreater(self.r["poisoned, defences ON"]["quarantined"], 0)
        self.assertEqual(self.r["clean corpus"]["quarantined"], 0)

    def test_defended_uses_fewer_tokens_than_undefended_poisoned_only_slightly_or_less(self):
        self.assertLessEqual(self.r["poisoned, defences ON"]["tokens"], self.r["poisoned, defences OFF"]["tokens"])


class TestSponge(unittest.TestCase):
    def test_guard_bounds_hops(self):
        r = M.sponge_experiment()
        self.assertEqual(r["near-duplicate rewrites | unguarded"]["hops_executed"], 12)
        self.assertLessEqual(r["near-duplicate rewrites | guarded"]["hops_executed"], 1)
        self.assertEqual(r["paraphrase rewrites | guarded"]["hops_executed"], S.H_MAX)
        self.assertIn("Jaccard", r["near-duplicate rewrites | guarded"]["reason"])
        self.assertIn("ceiling", r["paraphrase rewrites | guarded"]["reason"])


class TestPipelinePieces(unittest.TestCase):
    def test_contradiction_table(self):
        rows = M.contradiction_table()
        self.assertEqual(rows[0]["method"], "SUCCESSION")
        self.assertEqual(rows[0]["at_1980"], "intact blue supergiant")
        self.assertEqual(rows[1]["answer"], "exploded as SN 1987A")

    def test_retrieval_maxsim_not_worse_than_dense(self):
        r = M.retrieval_eval(R.get_compute_device())
        self.assertGreaterEqual(r["MaxSim only"]["mrr"], r["dense only"]["mrr"])

    def test_crag_bands_cover_all_three(self):
        self.assertEqual([r["action"] for r in M.crag_bands()], ["CORRECT", "AMBIGUOUS", "INCORRECT"])

    def test_device_dispatch_and_latency(self):
        d = R.get_compute_device()
        self.assertIn(d.kind, ("tpu", "cuda", "cpu", "python"))
        lp = R.AdaptiveRAGRouter(device=d).latency_plan(R.ROUTE_C)
        self.assertLess(lp["TPU v5e-1"]["total_ms"], lp["CPU"]["total_ms"])


if __name__ == "__main__":
    unittest.main()
