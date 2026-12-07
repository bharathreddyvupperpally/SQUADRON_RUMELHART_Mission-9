"""adaptive_rag_tpu_router.py - Station 1 (Systems Architect), SEC-09-LMC
Hardware-aware Adaptive RAG router and TorchTPU device dispatcher.

get_compute_device()   probes torch_tpu (torch.device("tpu")) -> cuda -> cpu, never crashes, returns a DeviceInfo
                       with the full probe log. Works without torch (backend "python"), so the whole squad code runs
                       anywhere; on Colab TPU v5e-1 it picks the TPU when torch_tpu is installed.
AdaptiveRAGRouter      classifies a query as Route A (NO_RETRIEVAL), B (SINGLE_HOP_RAG) or C (MULTI_HOP_AGENTIC)
                       from transparent, hand-written features; decomposes Route C into ordered sub-queries with
                       resolved references; estimates latency with a roofline model (TPU v5e-1 HBM vs CPU).
benchmark_device()     measures a real matmul on the device that was found (used for the Free-TPU hardware report).

Limits: the classifier is rule-based (a stand-in for the small learned complexity classifier of Adaptive-RAG,
Jeong et al. 2024). The latency numbers are a roofline ESTIMATE from public hardware specs, not TPU measurements.
Standard library only (torch is optional).   Run: python adaptive_rag_tpu_router.py
"""
from __future__ import annotations

import importlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

ROUTE_A, ROUTE_B, ROUTE_C = "NO_RETRIEVAL", "SINGLE_HOP_RAG", "MULTI_HOP_AGENTIC"
ENV_FORCE = "AURA_FORCE_DEVICE"        # "tpu" | "cuda" | "cpu" | "python": for tests and dry runs


# =============================================================================== device dispatcher
@dataclass
class DeviceInfo:
    kind: str                 # tpu | cuda | cpu | python
    device: object            # torch.device, or the string "python"
    backend: str              # torch_tpu | torch | pure-python
    probe_log: List[str] = field(default_factory=list)
    simulated: bool = False   # True when forced through AURA_FORCE_DEVICE without the hardware

    @property
    def is_accelerator(self) -> bool:
        return self.kind in ("tpu", "cuda")

    def summary(self) -> str:
        return f"{self.kind} ({self.backend})" + (" [forced, not detected]" if self.simulated else "")


def _try_import(name: str):
    try:
        return importlib.import_module(name), None
    except Exception as e:                                   # ImportError, OSError from broken wheels, ...
        return None, f"{type(e).__name__}: {str(e)[:80]}"


def get_compute_device(prefer: Optional[str] = None) -> DeviceInfo:
    """Probe order torch_tpu -> cuda -> cpu (spec). `prefer` or $AURA_FORCE_DEVICE can only force a *lower or equal*
    device when the hardware really exists; a forced device that is missing is reported as simulated and the
    real fallback is used for tensors, so nothing silently pretends to run on a TPU."""
    log: List[str] = []
    forced = prefer or os.environ.get(ENV_FORCE)
    torch, err = _try_import("torch")
    if torch is None:
        log.append(f"torch: not importable ({err})")
        return DeviceInfo("python", "python", "pure-python", log, simulated=bool(forced and forced != "python"))
    log.append(f"torch {getattr(torch, '__version__', '?')} imported")
    found = None
    # 1. open-source TorchTPU: importing torch_tpu registers the "tpu" device
    tt, err = _try_import("torch_tpu")
    if tt is None:
        log.append(f"torch_tpu: not available ({err})")
    else:
        try:
            dev = torch.device("tpu")
            torch.zeros(1, device=dev)                       # real allocation proves the device works
            log.append("torch_tpu: torch.device('tpu') allocated a tensor")
            found = DeviceInfo("tpu", dev, "torch_tpu", log)
        except Exception as e:
            log.append(f"torch_tpu: import ok but device failed ({type(e).__name__}: {str(e)[:60]})")
    # 2. CUDA
    if found is None:
        try:
            if torch.cuda.is_available():
                log.append(f"cuda: available, {torch.cuda.get_device_name(0)}")
                found = DeviceInfo("cuda", torch.device("cuda"), "torch", log)
            else:
                log.append("cuda: not available")
        except Exception as e:
            log.append(f"cuda: probe failed ({type(e).__name__})")
    # 3. CPU
    if found is None:
        log.append("cpu: using torch CPU")
        found = DeviceInfo("cpu", torch.device("cpu"), "torch", log)
    if forced and forced != found.kind and forced in ("tpu", "cuda", "cpu", "python"):
        log.append(f"forced '{forced}' requested but not present: running on {found.kind}; label kept simulated")
        found.simulated = True
    return found


# =============================================================================== roofline latency model
@dataclass(frozen=True)
class HardwareSpec:
    name: str
    mem_bw_gbs: float        # memory bandwidth, GB/s
    peak_tflops: float       # dense matmul peak, TFLOP/s at the working dtype
    bytes_per_elem: int      # bfloat16 = 2, float32 = 4
    launch_ms: float         # fixed dispatch / kernel launch overhead per retrieval call
    efficiency: float        # fraction of peak actually reached


# Public figures: TPU v5e: 16 GB HBM2e at 819 GB/s, 197 TFLOP/s bf16 (Google Cloud documentation).
# CPU row is an assumption for a 2-vCPU Colab host (DDR4, ~25 GB/s, ~0.1 TFLOP/s fp32).
TPU_V5E = HardwareSpec("TPU v5e-1 (bfloat16, HBM)", 819.0, 197.0, 2, 0.35, 0.30)
CPU_HOST = HardwareSpec("CPU host (float32, DDR)", 25.0, 0.10, 4, 0.05, 0.60)
SPECS = {"tpu": TPU_V5E, "cpu": CPU_HOST, "python": CPU_HOST, "cuda": HardwareSpec("GPU (assumed T4, fp16)", 320.0, 65.0, 2, 0.15, 0.35)}


def estimate_retrieval_ms(spec: HardwareSpec, n_docs: int, doc_tokens: int, dim: int, q_tokens: int = 16) -> Dict[str, float]:
    """Late-interaction scan: every doc token is read once (memory term) and multiplied with every query token
    (compute term). latency = max(memory, compute) + launch overhead (roofline)."""
    elems = n_docs * doc_tokens * dim
    mem_s = elems * spec.bytes_per_elem / (spec.mem_bw_gbs * 1e9)
    flops = 2.0 * q_tokens * n_docs * doc_tokens * dim
    comp_s = flops / (spec.peak_tflops * 1e12 * spec.efficiency)
    total = max(mem_s, comp_s) * 1e3 + spec.launch_ms
    return dict(memory_ms=mem_s * 1e3, compute_ms=comp_s * 1e3, total_ms=total,
                bound="memory" if mem_s >= comp_s else "compute")


@dataclass(frozen=True)
class LatencyBudget:
    route: str
    budget_ms: float
    hops: int


BUDGETS = {ROUTE_A: LatencyBudget(ROUTE_A, 60.0, 0), ROUTE_B: LatencyBudget(ROUTE_B, 400.0, 1), ROUTE_C: LatencyBudget(ROUTE_C, 2500.0, 3)}
LLM_MS = {ROUTE_A: 40.0, ROUTE_B: 120.0, ROUTE_C: 120.0}          # assumed generation cost per model call (same on all devices)


# =============================================================================== router
DOMAIN_TERMS = [
    "sanduleak", "sn 1987a", "1987a", "supernova", "progenitor", "tarantula", "30 doradus", "lmc", "magellanic",
    "kamiokande", "neutrino", "catalog", "catalogue", "relay", "hbm", "tpu", "archive", "telemetry",
    "blue supergiant", "remnant", "ring", "light echo", "milky way", "cygnus", "flux", "sector",
]
PARAMETRIC_PATTERNS = [
    r"^(hi|hello|hey|thanks|thank you)\b", r"^what is (a|an|the) (black hole|neutron star|supernova|nebula|light[- ]year|galaxy|star|parsec)\??$",
    r"^define \w+( \w+)?\??$", r"^(what is|calculate|compute) \d+\s*[-+*/x]\s*\d+", r"^how many (planets|days|hours|minutes) ",
    r"^(who|what) (is|was) (isaac newton|albert einstein|galileo)\b", r"^(explain|what does) (e=mc|redshift|parallax)",
    r"\b(speed of light|boltzmann|planck constant|newton's second law)\b",
]
MULTI_MARKERS = [
    r"\bcompare\b", r"\breconcile\b", r"\bresolve\b", r"\bconflict", r"\bcontradict", r"\bdiscrepanc", r"\bboth\b",
    r"\bbefore and after\b", r"\bthen\b", r"\bwhich of\b", r"\bwho .* and (what|which|where|when)\b", r"\bdespite\b",
    r"\bwhy did .* (and|but)\b", r"\bhow (does|did|do) .* (relate|differ|change)\b", r"\bversus\b|\bvs\.?\b",
    r"\bwhose\b", r"\b(agree|consistent with|corroborate)",
]
TEMPORAL_CONTRAST = re.compile(r"\b(pre|post)[- ]?1987\b|\bbefore (the )?(1987|supernova|explosion)\b|\bafter (the )?(1987|supernova|explosion)\b|\b19[0-9]{2}\b.*\b19[0-9]{2}\b")
SPLIT_RE = re.compile(r"\s*(?:;|,\s*(?:and\s+)?(?:then\s+)?|\s+and then\s+|\s+then\s+|\s+and\s+(?=(?:what|which|who|where|when|why|how|did|does|is|was|are|were)\b)|\s+while\s+|\s+whereas\s+)\s*", re.I)
REF_RE = re.compile(r"\b(it|its|that star|this star|that object|the same (star|object)|the latter)\b", re.I)
WH = re.compile(r"\b(what|which|who|whom|whose|where|when|why|how)\b", re.I)


@dataclass
class RouteDecision:
    query: str
    route: str
    score: float
    features: Dict[str, float]
    rationale: str


@dataclass
class SubQuery:
    idx: int
    text: str
    depends_on: List[int]


class AdaptiveRAGRouter:
    """Score = 0.6*entities + 1.2*clauses_beyond_first + 1.0*multi_marker + 1.0*temporal_contrast + 0.5*long.
    A if there is no domain entity and a parametric pattern (or score < 0.5); C if score >= 2.2 or clauses >= 2;
    otherwise B. Every feature is visible in RouteDecision.features."""

    def __init__(self, a_max: float = 0.5, c_min: float = 2.2, device: Optional[DeviceInfo] = None):
        self.a_max, self.c_min = a_max, c_min
        self.device = device or get_compute_device()

    # ---- features ----------------------------------------------------------------------------
    @staticmethod
    def features(query: str) -> Dict[str, float]:
        q = query.lower().strip()
        hits = [t for t in DOMAIN_TERMS if t in q]
        hits = [t for t in hits if not any(t != u and t in u for u in hits)]      # "1987a" inside "sn 1987a" counts once
        ents = min(len(hits), 2)                                                    # cap: many names is not many hops
        parts = [p for p in SPLIT_RE.split(q) if p and len(p.split()) >= 2]
        wh_parts = sum(1 for p in parts if WH.search(p))
        clauses = max(1, wh_parts if wh_parts else len(parts))
        semi = [p for p in q.split(";") if len(p.split()) >= 2]
        clauses = max(clauses, len(semi))                                           # ';' always separates questions
        marker = 1.0 if any(re.search(p, q) for p in MULTI_MARKERS) else 0.0
        temporal = 1.0 if TEMPORAL_CONTRAST.search(q) else 0.0
        parametric = 1.0 if any(re.search(p, q) for p in PARAMETRIC_PATTERNS) else 0.0
        return dict(entities=float(ents), clauses=float(clauses), multi_marker=marker, temporal_contrast=temporal,
                    parametric=parametric, long=1.0 if len(q.split()) >= 22 else 0.0, words=float(len(q.split())))

    def classify(self, query: str) -> RouteDecision:
        f = self.features(query)
        score = 0.6 * f["entities"] + 1.2 * (f["clauses"] - 1) + 1.0 * f["multi_marker"] + 1.0 * f["temporal_contrast"] + 0.5 * f["long"]
        if f["parametric"] and f["entities"] == 0 and f["clauses"] == 1:
            route, why = ROUTE_A, "generic parametric question with no archive entity"
        elif f["clauses"] >= 2 or score >= self.c_min:
            route, why = ROUTE_C, f"{int(f['clauses'])} clause(s), marker={int(f['multi_marker'])}, temporal={int(f['temporal_contrast'])}"
        elif score < self.a_max and f["entities"] == 0:
            route, why = ROUTE_A, "no archive entity, no multi-hop cue"
        else:
            route, why = ROUTE_B, "one archive lookup is enough"
        return RouteDecision(query, route, round(score, 2), f, why)

    # ---- decomposition --------------------------------------------------------------------------
    def decompose(self, query: str) -> List[SubQuery]:
        """Ordered sub-queries. A pronoun-like reference ('it', 'that star') is replaced by the main entity of the
        previous sub-query and recorded as a dependency, so sub-query k can only run after k-1 returned."""
        raw = [p.strip(" ?.") for p in SPLIT_RE.split(query.strip()) if p and len(p.split()) >= 2]
        if len(raw) <= 1:
            q = query.strip()
            if re.search(r"\bcompare\b|\breconcile\b|\bresolve\b|\bconflict", q, re.I) and TEMPORAL_CONTRAST.search(q.lower()) is None:
                ents = [t for t in DOMAIN_TERMS if t in q.lower()][:2]
                if len(ents) == 2:
                    raw = [f"What do the archives say about {ents[0]}", f"What do the archives say about {ents[1]}", q.strip(" ?.")]
            if len(raw) <= 1:
                m = re.search(r"\b(pre|post)[- ]?1987\b", q, re.I)
                if m or TEMPORAL_CONTRAST.search(q.lower()):
                    base = re.sub(r"\b(before and after|pre[- ]?1987 and post[- ]?1987|compare|between)\b", "", q, flags=re.I).strip(" ?.")
                    raw = [f"{base} (pre-1987 records)", f"{base} (post-1987 telemetry)", f"Reconcile the two eras: {base}"]
        out: List[SubQuery] = []
        prev_entity = None
        for i, text in enumerate(raw):
            deps: List[int] = []
            if i > 0 and REF_RE.search(text) and prev_entity:
                text = REF_RE.sub(prev_entity, text, count=1)
                deps = [i - 1]
            elif i > 0 and out and not [t for t in DOMAIN_TERMS if t in text.lower()]:
                deps = [i - 1]                                  # no entity of its own: needs the previous answer
            if not WH.search(text) and not text.endswith("?"):
                text = text[0].upper() + text[1:]
            text = re.sub(r"^(then|also)\s+", "", text, flags=re.I)
            out.append(SubQuery(i, text + ("?" if not text.endswith("?") else ""), deps))
            ents = [t for t in DOMAIN_TERMS if t in text.lower()]
            prev_entity = max(ents, key=len) if ents else prev_entity
        return out

    # ---- latency ---------------------------------------------------------------------------------------
    def latency_plan(self, route: str, n_docs: int = 50_000, doc_tokens: int = 128, dim: int = 128,
                     n_subqueries: int = 3) -> Dict[str, Dict[str, float]]:
        """Estimated end-to-end ms per device for this route (retrieval roofline + assumed LLM calls)."""
        hops = {ROUTE_A: 0, ROUTE_B: 1, ROUTE_C: max(1, min(n_subqueries, 3))}[route]
        res = {}
        for name, key in (("TPU v5e-1", "tpu"), ("CPU", "cpu")):
            r = estimate_retrieval_ms(SPECS[key], n_docs, doc_tokens, dim) if hops else dict(total_ms=0.0, bound="-", memory_ms=0.0, compute_ms=0.0)
            calls = 1 if route != ROUTE_C else hops + 1
            total = hops * r["total_ms"] + calls * LLM_MS[route]
            res[name] = dict(retrieval_ms=round(hops * r["total_ms"], 2), llm_ms=calls * LLM_MS[route], total_ms=round(total, 2),
                             budget_ms=BUDGETS[route].budget_ms, within_budget=total <= BUDGETS[route].budget_ms, bound=r["bound"])
        res["speedup_retrieval"] = {"x": round(res["CPU"]["retrieval_ms"] / res["TPU v5e-1"]["retrieval_ms"], 1) if hops else 1.0}
        return res

    def route(self, query: str) -> Dict[str, object]:
        d = self.classify(query)
        subs = self.decompose(query) if d.route == ROUTE_C else []
        return dict(decision=d, subqueries=subs, latency=self.latency_plan(d.route, n_subqueries=max(1, len(subs))))


# =============================================================================== measured benchmark
def benchmark_device(info: Optional[DeviceInfo] = None, sizes=((64, 128, 128), (512, 128, 128), (2048, 128, 128)), reps: int = 5) -> Dict[str, object]:
    """Real timing of the ColBERT-style einsum on the dispatcher's device. On Colab TPU this fills the
    hardware report; here it measures whatever device exists. Returns rows (n_docs, doc_tokens, dim, ms)."""
    info = info or get_compute_device()
    rows = []
    torch, _ = _try_import("torch")
    for n, m, d in sizes:
        if torch is None:
            import random
            rnd = random.Random(0)
            q = [[rnd.random() for _ in range(d)] for _ in range(8)]
            docs = [[[rnd.random() for _ in range(d)] for _ in range(min(m, 8))] for _ in range(min(n, 16))]
            t0 = time.perf_counter()
            for _ in range(reps):
                for doc in docs:
                    for qt in q:
                        max(sum(a * b for a, b in zip(qt, dt)) for dt in doc)
            ms = (time.perf_counter() - t0) / reps * 1e3
            rows.append(dict(n_docs=min(n, 16), doc_tokens=min(m, 8), dim=d, ms=round(ms, 3), note="pure python, reduced size"))
            continue
        dev = info.device if info.kind in ("tpu", "cuda", "cpu") and not info.simulated else torch.device("cpu")
        dt = torch.bfloat16
        q = torch.randn(16, d, dtype=torch.float32).to(dev).to(dt)
        docs = torch.randn(n, m, d, dtype=torch.float32).to(dev).to(dt)
        def once():
            s = torch.einsum("id,mjd->mij", q, docs).amax(dim=2).sum(dim=1)
            return float(s.float().sum().cpu())                 # .cpu() forces completion on async devices
        once()                                                   # warm-up (compilation on TPU)
        t0 = time.perf_counter()
        for _ in range(reps):
            once()
        rows.append(dict(n_docs=n, doc_tokens=m, dim=d, ms=round((time.perf_counter() - t0) / reps * 1e3, 3), note=str(dev)))
    return dict(device=info.summary(), rows=rows)


# =============================================================================== demo
LABELED = [   # (query, gold route): the tuning set the rules were fitted on.
    ("Hello AURA", ROUTE_A), ("What is a black hole?", ROUTE_A), ("Define parallax", ROUTE_A), ("What is 12 * 7?", ROUTE_A),
    ("Explain redshift", ROUTE_A), ("What is the speed of light?", ROUTE_A), ("Thanks", ROUTE_A), ("What is a light-year?", ROUTE_A),
    ("Which star was Sanduleak -69 202?", ROUTE_B), ("When did Kamiokande detect the SN 1987A neutrinos?", ROUTE_B),
    ("What is the distance to the Tarantula Nebula?", ROUTE_B), ("What does the relay log say about the 30 Doradus flux?", ROUTE_B),
    ("Where is the SN 1987A remnant?", ROUTE_B), ("List the catalog entries for the LMC blue supergiants", ROUTE_B),
    ("What colour was the Sanduleak progenitor?", ROUTE_B), ("How bright is 30 Doradus?", ROUTE_B),
    ("Compare the pre-1987 catalog entry for Sanduleak -69 202 with the post-1987 SN 1987A telemetry", ROUTE_C),
    ("Which star exploded in the LMC in 1987, and what was its mass according to the older catalogs?", ROUTE_C),
    ("Reconcile why Sanduleak -69 202 is listed as intact but SN 1987A telemetry says it exploded", ROUTE_C),
    ("Find the progenitor of SN 1987A, then check whether the relay archive still lists it, and explain any conflict", ROUTE_C),
    ("Who detected the neutrinos, and when did the optical flash reach Earth; then compare the two arrival times", ROUTE_C),
    ("What does the Milky Way catalog say about blue supergiants and how does that differ from the LMC telemetry after 1987?", ROUTE_C),
]
HELD_OUT = [  # written after a first rule version; its 2 misses were then fixed, so treat 100% as optimistic (small, self-written)
    ("Hi there", ROUTE_A), ("What is a neutron star?", ROUTE_A), ("Define nebula", ROUTE_A), ("How many days are in a year?", ROUTE_A),
    ("What is the Sanduleak -69 202 catalog magnitude?", ROUTE_B), ("Where does the relay archive store 1987A light echo data?", ROUTE_B),
    ("What is the diameter of the SN 1987A ring?", ROUTE_B), ("Give the Tarantula Nebula distance", ROUTE_B),
    ("Which catalog lists the progenitor of SN 1987A and does the telemetry agree with it?", ROUTE_C),
    ("Is Sanduleak -69 202 still intact; also, what did the neutrino burst imply about its core?", ROUTE_C),
    ("Compare pre-1987 and post-1987 records of the LMC blue supergiant", ROUTE_C),
    ("Who first reported the supernova, and which archive confirms it, then reconcile the dates", ROUTE_C),
]


def evaluate(router: AdaptiveRAGRouter, data) -> Tuple[float, List[Tuple[str, str, str]]]:
    wrong = []
    for q, gold in data:
        r = router.classify(q).route
        if r != gold:
            wrong.append((q, gold, r))
    return 1 - len(wrong) / len(data), wrong


def main() -> None:
    info = get_compute_device()
    print("SEC-09-LMC  Station 1  Adaptive RAG router and TorchTPU dispatcher\n")
    print("Device probe:", info.summary())
    for line in info.probe_log:
        print("  ", line)
    router = AdaptiveRAGRouter(device=info)
    print("\nRouting examples")
    show = [LABELED[0][0], LABELED[8][0], LABELED[16][0], LABELED[20][0]]
    for q in show:
        out = router.route(q)
        d = out["decision"]
        print(f"  [{d.route:<18}] score {d.score:<4} {q[:70]}")
        for s in out["subqueries"]:
            print(f"        sub {s.idx} (after {s.depends_on or '-'}): {s.text}")
    print("\nAccuracy of the rule router")
    for name, data in (("tuning set", LABELED), ("2nd set (re-fit)", HELD_OUT)):
        acc, wrong = evaluate(router, data)
        print(f"  {name:<13} {acc:.1%}  ({len(data) - len(wrong)}/{len(data)})")
        for q, g, r in wrong:
            print(f"      MISS {q[:60]!r}: gold {g}, got {r}")
    print("\nEstimated latency per route (roofline; 50,000 docs x 128 tokens x 128 dim; assumed LLM 40-120 ms/call)")
    print(f"  {'route':<18}{'device':<11}{'retrieval':>10}{'llm':>8}{'total':>9}{'budget':>8}  fits")
    for route in (ROUTE_A, ROUTE_B, ROUTE_C):
        lp = router.latency_plan(route)
        for dev in ("TPU v5e-1", "CPU"):
            x = lp[dev]
            print(f"  {route:<18}{dev:<11}{x['retrieval_ms']:>10}{x['llm_ms']:>8}{x['total_ms']:>9}{x['budget_ms']:>8}  {x['within_budget']}")
    est_t, est_c = estimate_retrieval_ms(TPU_V5E, 50_000, 128, 128), estimate_retrieval_ms(CPU_HOST, 50_000, 128, 128)
    print(f"  one retrieval scan: TPU {est_t['total_ms']:.2f} ms ({est_t['bound']}-bound) vs CPU {est_c['total_ms']:.1f} ms ({est_c['bound']}-bound): "
          f"{est_c['total_ms'] / est_t['total_ms']:.0f}x in the model")
    print("\nMeasured on this machine (real einsum timing):")
    bm = benchmark_device(info)
    print("  device:", bm["device"])
    for r in bm["rows"]:
        print(f"   docs={r['n_docs']:<5} tokens={r['doc_tokens']:<4} dim={r['dim']:<4} {r['ms']:>9} ms   {r['note']}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "router_results.json"), "w") as f:
        json.dump(dict(device=info.summary(), probe=info.probe_log, benchmark=bm,
                       accuracy=dict(tuning=evaluate(router, LABELED)[0], held_out=evaluate(router, HELD_OUT)[0])), f, indent=1)
    print("\nwrote router_results.json")


if __name__ == "__main__":
    main()
