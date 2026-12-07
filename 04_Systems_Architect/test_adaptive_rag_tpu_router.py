"""Tests for Station 1. Run: python -m unittest test_adaptive_rag_tpu_router -v"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_rag_tpu_router as R


class TestDevice(unittest.TestCase):
    def test_probe_returns_info_and_log(self):
        d = R.get_compute_device()
        self.assertIn(d.kind, ("tpu", "cuda", "cpu", "python"))
        self.assertTrue(d.probe_log)

    def test_forced_missing_tpu_is_flagged_simulated(self):
        d = R.get_compute_device(prefer="tpu")
        if d.kind != "tpu":
            self.assertTrue(d.simulated)

    def test_no_torch_falls_back_to_python(self):
        real = R._try_import
        R._try_import = lambda name: (None, "ImportError: blocked")
        try:
            d = R.get_compute_device()
        finally:
            R._try_import = real
        self.assertEqual(d.kind, "python")


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.r = R.AdaptiveRAGRouter()

    def test_routes(self):
        self.assertEqual(self.r.classify("What is a black hole?").route, R.ROUTE_A)
        self.assertEqual(self.r.classify("Which star was Sanduleak -69 202?").route, R.ROUTE_B)
        self.assertEqual(self.r.classify("Compare the pre-1987 catalog entry for Sanduleak -69 202 with the post-1987 SN 1987A telemetry").route, R.ROUTE_C)

    def test_accuracy_floor(self):
        self.assertGreaterEqual(R.evaluate(self.r, R.LABELED)[0], 0.9)
        self.assertGreaterEqual(R.evaluate(self.r, R.HELD_OUT)[0], 0.8)

    def test_decompose_orders_and_resolves_reference(self):
        subs = self.r.decompose("Find the progenitor of SN 1987A, then check whether it is still in the relay archive")
        self.assertGreaterEqual(len(subs), 2)
        self.assertEqual(subs[1].depends_on, [0])
        self.assertNotIn(" it ", " " + subs[1].text.lower() + " ")

    def test_route_c_has_subqueries_others_none(self):
        self.assertTrue(self.r.route("Reconcile why Sanduleak -69 202 is listed as intact but SN 1987A telemetry says it exploded")["subqueries"])
        self.assertEqual(self.r.route("Hello")["subqueries"], [])


class TestLatency(unittest.TestCase):
    def test_tpu_faster_than_cpu_in_model(self):
        t = R.estimate_retrieval_ms(R.TPU_V5E, 50000, 128, 128)
        c = R.estimate_retrieval_ms(R.CPU_HOST, 50000, 128, 128)
        self.assertLess(t["total_ms"], c["total_ms"])

    def test_scales_with_corpus(self):
        a = R.estimate_retrieval_ms(R.CPU_HOST, 1000, 128, 128)["total_ms"]
        b = R.estimate_retrieval_ms(R.CPU_HOST, 100000, 128, 128)["total_ms"]
        self.assertGreater(b, a)

    def test_route_a_no_retrieval_cost(self):
        self.assertEqual(R.AdaptiveRAGRouter().latency_plan(R.ROUTE_A)["CPU"]["retrieval_ms"], 0)

    def test_benchmark_runs(self):
        bm = R.benchmark_device(sizes=((8, 16, 32),), reps=1)
        self.assertEqual(len(bm["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
