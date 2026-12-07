"""tpu_smoke_test.py - run this on Colab TPU v5e-1 (Option 1), Kaggle (Option 2) or a TRC TPU VM (Option 3).
Prints which device the dispatcher found, times the ColBERT einsum on it and writes tpu_benchmark.json.
On a machine without a TPU it still runs on cuda/cpu and says so. Run: python tpu_smoke_test.py"""
import json, os, sys, platform
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adaptive_rag_tpu_router as R

info = R.get_compute_device()
print("python", platform.python_version(), "|", platform.platform())
print("dispatcher:", info.summary())
for l in info.probe_log:
    print("  ", l)
bm = R.benchmark_device(info, sizes=((512, 128, 128), (4096, 128, 128), (16384, 128, 128)), reps=10)
for r in bm["rows"]:
    print(f"  docs={r['n_docs']:<6} {r['ms']:>9} ms  on {r['note']}")
est = R.estimate_retrieval_ms(R.TPU_V5E if info.kind == "tpu" else R.CPU_HOST, 16384, 128, 128)
print("roofline estimate for 16384 docs:", round(est["total_ms"], 2), "ms (", est["bound"], "-bound )")
with open(os.path.join(HERE, "tpu_benchmark.json"), "w") as f:
    json.dump(dict(device=info.summary(), probe=info.probe_log, benchmark=bm, platform=platform.platform()), f, indent=1)
print("wrote tpu_benchmark.json")
