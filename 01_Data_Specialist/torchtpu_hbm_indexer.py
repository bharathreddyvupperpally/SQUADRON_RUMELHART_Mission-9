"""torchtpu_hbm_indexer.py - Station 3 (Data & Payload Specialist), SEC-09-LMC
(1) TorchTPUHBMIndexer: token-level document index pinned on the accelerator in bfloat16 (HBM on a TPU v5e-1),
    dense (mean-pooled) scoring and ColBERT MaxSim late interaction:
        sim[m,i,j] = einsum("id,mjd->mij", q_tokens, doc_tokens);  score[m] = mean_i max_j sim  (padding masked)
(2) EpistemicContradictionResolver: resolves conflicting entity-attribute claims by source reliability, recency
    and temporal validity (Sanduleak -69 202 "intact" in the 1978 catalog vs "exploded" in SN 1987A telemetry).

Device: pass a DeviceInfo-like object (anything with .kind and .device), or leave None to use CPU. Without torch the
same maths runs in pure Python (slow, small corpora only), so tests pass everywhere. Embeddings are deterministic
hashed token vectors: identical tokens match exactly, different words never match. That is a stand-in for the
learned ColBERT encoder, so retrieval quality here is lexical; the tensor shapes, dtype and masking are the real thing.
Run: python torchtpu_hbm_indexer.py
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import torch
except Exception:                       # torch is optional
    torch = None

STOP = set("a an the of in on at to for from by with and or is are was were be it its this that what which who when where how did do does".split())


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower().replace("°", " "))
    return [t for t in toks if t not in STOP]


_VEC_CACHE: Dict[Tuple[str, int], List[float]] = {}


def token_vector(tok: str, dim: int) -> List[float]:
    """Deterministic unit vector for a token (hash-seeded Gaussian)."""
    key = (tok, dim)
    if key not in _VEC_CACHE:
        rng = random.Random(int.from_bytes(hashlib.sha256(tok.encode()).digest()[:8], "big"))
        v = [rng.gauss(0, 1) for _ in range(dim)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        _VEC_CACHE[key] = [x / n for x in v]
    return _VEC_CACHE[key]


@dataclass
class Hit:
    doc_id: str
    score: float
    dense: float
    maxsim: float


class TorchTPUHBMIndexer:
    def __init__(self, dim: int = 64, max_doc_tokens: int = 48, max_q_tokens: int = 16, device_info=None, use_torch: bool = True):
        self.dim, self.M, self.Q = dim, max_doc_tokens, max_q_tokens
        self.ids: List[str] = []
        self.texts: Dict[str, str] = {}
        self._docs_tokens: List[List[str]] = []
        self.use_torch = bool(use_torch and torch is not None)
        self.device = None
        self.device_kind = "python"
        if self.use_torch:
            self.device = getattr(device_info, "device", None) if device_info is not None else None
            self.device_kind = getattr(device_info, "kind", "cpu") if device_info is not None else "cpu"
            if self.device is None or self.device == "python" or getattr(device_info, "simulated", False):
                self.device, self.device_kind = torch.device("cpu"), "cpu"
        self.doc_t = None       # [N, M, D] bfloat16 on device
        self.mask_t = None      # [N, M] bool
        self.dense_t = None     # [N, D] bfloat16
        self._py_docs: List[List[List[float]]] = []

    # ------------------------------------------------------------------ build
    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.texts:
            raise ValueError(f"duplicate doc_id {doc_id}")
        self.ids.append(doc_id)
        self.texts[doc_id] = text
        self._docs_tokens.append(tokenize(text)[: self.M])

    def _embed(self, toks: List[str]) -> List[List[float]]:
        return [token_vector(t, self.dim) for t in toks]

    def build(self) -> "TorchTPUHBMIndexer":
        n = len(self.ids)
        if n == 0:
            raise ValueError("empty index")
        if self.use_torch:
            arr = torch.zeros(n, self.M, self.dim, dtype=torch.float32)
            mask = torch.zeros(n, self.M, dtype=torch.bool)
            for i, toks in enumerate(self._docs_tokens):
                if toks:
                    arr[i, : len(toks)] = torch.tensor(self._embed(toks))
                    mask[i, : len(toks)] = True
            dense = arr.sum(1)
            dense = dense / dense.norm(dim=1, keepdim=True).clamp_min(1e-9)
            # .to(device) pins the corpus in accelerator memory (HBM on TPU); bfloat16 halves the footprint vs float32
            self.doc_t = arr.to(torch.bfloat16).to(self.device)
            self.mask_t = mask.to(self.device)
            self.dense_t = dense.to(torch.bfloat16).to(self.device)
        else:
            self._py_docs = [self._embed(t) for t in self._docs_tokens]
        return self

    @property
    def backend(self) -> str:
        return f"torch/{self.device_kind}/bfloat16" if self.use_torch else "pure-python/float64"

    def hbm_bytes(self) -> Dict[str, int]:
        n = len(self.ids)
        bf16 = n * self.M * self.dim * 2 + n * self.dim * 2 + n * self.M
        f32 = n * self.M * self.dim * 4 + n * self.dim * 4 + n * self.M
        return dict(bfloat16=bf16, float32=f32, saved=f32 - bf16)

    # ------------------------------------------------------------------ score
    def _query(self, query: str) -> List[str]:
        return tokenize(query)[: self.Q]

    def scores(self, query: str) -> Tuple[List[float], List[float]]:
        """Return (dense_scores, maxsim_scores), one per doc in insertion order."""
        qt = self._query(query)
        if not qt:
            return [0.0] * len(self.ids), [0.0] * len(self.ids)
        if self.use_torch:
            q = torch.tensor(self._embed(qt), dtype=torch.float32).to(torch.bfloat16).to(self.device)   # [i, d]
            qv = q.float().sum(0)
            qv = (qv / qv.norm().clamp_min(1e-9)).to(torch.bfloat16)
            dense = (self.dense_t @ qv).float()
            sim = torch.einsum("id,mjd->mij", q, self.doc_t).float()                                      # [m, i, j]
            sim = sim.masked_fill(~self.mask_t[:, None, :], -1e4)                                         # padding never wins
            best = sim.amax(dim=2)                                                                        # [m, i]
            best = best.masked_fill(best < -1e3, 0.0)                                                     # empty doc
            maxsim = best.mean(dim=1)
            return [round(float(x), 4) for x in dense.cpu()], [round(float(x), 4) for x in maxsim.cpu()]
        q = self._embed(qt)
        qv = [sum(c) for c in zip(*q)]
        nq = math.sqrt(sum(x * x for x in qv)) or 1.0
        qv = [x / nq for x in qv]
        dense_s, max_s = [], []
        for doc in self._py_docs:
            if not doc:
                dense_s.append(0.0); max_s.append(0.0); continue
            dv = [sum(c) for c in zip(*doc)]
            nd = math.sqrt(sum(x * x for x in dv)) or 1.0
            dense_s.append(round(sum(a * b / nd for a, b in zip(qv, dv)), 4))
            max_s.append(round(sum(max(sum(a * b for a, b in zip(qt_, dt)) for dt in doc) for qt_ in q) / len(q), 4))
        return dense_s, max_s

    def search(self, query: str, k: int = 3, alpha: float = 0.7, prefilter: Optional[int] = None) -> List[Hit]:
        """score = alpha*maxsim + (1-alpha)*dense. With prefilter=P only the P best dense docs are reranked by MaxSim."""
        dense, maxsim = self.scores(query)
        cand = range(len(self.ids))
        if prefilter:
            cand = sorted(cand, key=lambda i: -dense[i])[:prefilter]
        hits = [Hit(self.ids[i], round(alpha * maxsim[i] + (1 - alpha) * dense[i], 4), dense[i], maxsim[i]) for i in cand]
        return sorted(hits, key=lambda h: -h.score)[:k]


# =========================================================================== contradiction resolution
DEFAULT_RELIABILITY = {"relay_telemetry": 0.90, "peer_reviewed": 0.90, "observatory_log": 0.80, "catalog": 0.60, "news": 0.45, "forum": 0.25}


@dataclass
class Claim:
    entity: str
    attribute: str
    value: str
    source: str
    observed: int                    # year the claim was recorded
    valid_from: Optional[int] = None  # first year the statement is about; default = observed
    valid_to: Optional[int] = None    # None = asserted as still true when recorded


@dataclass
class Resolution:
    entity: str
    attribute: str
    answer: str
    method: str                      # SINGLE | AGREE | SUCCESSION | WEIGHTED_VOTE | CONTESTED
    timeline: List[Tuple[str, int, Optional[int], str]]   # (value, from, to, source)
    weights: Dict[str, float]
    rejected: List[Tuple[Claim, str]]
    note: str

    def status_at(self, year: int) -> Optional[str]:
        hit = [v for v, a, b, _ in self.timeline if a <= year and (b is None or year <= b)]
        return hit[-1] if hit else None


class EpistemicContradictionResolver:
    def __init__(self, reference_year: int = 2026, tau: float = 25.0, reliability: Optional[Dict[str, float]] = None,
                 truncate_min_reliability: float = 0.5, contested_margin: float = 0.15):
        self.ref, self.tau = reference_year, tau
        self.rel = dict(DEFAULT_RELIABILITY if reliability is None else reliability)
        self.trunc_min, self.margin = truncate_min_reliability, contested_margin

    def weight(self, c: Claim) -> float:
        return round(self.rel.get(c.source, 0.3) * math.exp(-max(0, self.ref - c.observed) / self.tau), 4)

    def resolve(self, claims: Sequence[Claim]) -> Resolution:
        if not claims:
            raise ValueError("no claims")
        ent, att = claims[0].entity, claims[0].attribute
        if any((c.entity, c.attribute) != (ent, att) for c in claims):
            raise ValueError("resolve() takes claims about one entity-attribute pair")
        cs = sorted(claims, key=lambda c: (c.valid_from if c.valid_from is not None else c.observed, c.observed))
        values = {c.value.strip().lower() for c in cs}
        w = {f"{c.source}:{c.value}@{c.observed}": self.weight(c) for c in cs}
        if len(cs) == 1:
            c = cs[0]
            return Resolution(ent, att, c.value, "SINGLE", [(c.value, c.valid_from or c.observed, c.valid_to, c.source)], w, [], "one claim")
        if len(values) == 1:
            best = max(cs, key=self.weight)
            return Resolution(ent, att, best.value, "AGREE", [(best.value, min(c.valid_from or c.observed for c in cs), None, best.source)], w, [], "all sources agree")
        # effective validity: an open-ended claim stays open until a LATER claim from a reliable-enough source with a different value
        eff: List[Tuple[Claim, int, Optional[int]]] = []
        for i, c in enumerate(cs):
            start = c.valid_from if c.valid_from is not None else c.observed
            end = c.valid_to
            if end is None:
                later = [d for d in cs[i + 1:] if d.value.strip().lower() != c.value.strip().lower()
                         and self.rel.get(d.source, 0.3) >= self.trunc_min and (d.valid_from or d.observed) > start]
                if later:
                    end = min((d.valid_from or d.observed) for d in later) - 1
            eff.append((c, start, end))
        # overlapping validity between different values means a real conflict
        conflict = any(a[0].value.strip().lower() != b[0].value.strip().lower() and a[1] <= (b[2] if b[2] is not None else 10 ** 9) and b[1] <= (a[2] if a[2] is not None else 10 ** 9)
                       for ai, a in enumerate(eff) for b in eff[ai + 1:])
        if not conflict:
            timeline = [(c.value, s, e, c.source) for c, s, e in eff]
            cur = timeline[-1]
            return Resolution(ent, att, cur[0], "SUCCESSION", timeline, w, [],
                              f"both are true at different times; earlier records were truncated where a more reliable later source replaced them; current: {cur[0]}")
        ranked = sorted(cs, key=self.weight, reverse=True)
        top, runner = ranked[0], next(c for c in ranked if c.value.strip().lower() != ranked[0].value.strip().lower())
        gap = (self.weight(top) - self.weight(runner)) / max(self.weight(top), 1e-9)
        rejected = [(c, f"weight {self.weight(c)} < {self.weight(top)}") for c in cs if c.value.strip().lower() != top.value.strip().lower()]
        timeline = [(top.value, top.valid_from or top.observed, top.valid_to, top.source)]
        if gap < self.margin:
            return Resolution(ent, att, top.value, "CONTESTED", timeline, w, [], f"top two weights within {self.margin:.0%}: answer with both views, flag low confidence")
        return Resolution(ent, att, top.value, "WEIGHTED_VOTE", timeline, w, rejected, f"{top.source} outweighs by {gap:.0%}")


# =========================================================================== demo
CORPUS = {
    "C1": "Sanduleak -69 202 is a blue supergiant star in the Large Magellanic Cloud with spectral type B3 listed in the 1978 catalog",
    "T1": "SN 1987A telemetry shows the progenitor Sanduleak -69 202 exploded on 23 February 1987 and the star no longer exists",
    "N1": "Kamiokande II recorded eleven neutrino events from SN 1987A hours before the optical flash reached Earth",
    "H1": "The Tarantula Nebula 30 Doradus is the most active star forming region of the Local Group in the Large Magellanic Cloud",
    "H2": "HBM on a TPU v5e keeps the whole index resident on the accelerator in bfloat16",
    "X1": "Weekly cafeteria menu with pasta soup and salad",
}


def main() -> None:
    print("SEC-09-LMC  Station 3  TorchTPU HBM indexer + epistemic contradiction resolver\n")
    ix = TorchTPUHBMIndexer()
    for k, v in CORPUS.items():
        ix.add(k, v)
    ix.build()
    print("backend:", ix.backend, "| memory:", ix.hbm_bytes())
    for q in ("Sanduleak progenitor exploded SN 1987A", "neutrino events Kamiokande", "where is the index kept on the TPU"):
        print(f"\nQ: {q}")
        for h in ix.search(q, k=3):
            print(f"   {h.doc_id}  score {h.score:.3f}  dense {h.dense:.3f}  maxsim {h.maxsim:.3f}")
    print("\nContradiction resolution")
    r = EpistemicContradictionResolver()
    claims = [Claim("Sanduleak -69 202", "status", "intact blue supergiant", "catalog", 1978),
              Claim("Sanduleak -69 202", "status", "exploded as SN 1987A", "relay_telemetry", 1990, valid_from=1987)]
    res = r.resolve(claims)
    print(f"  {res.method}: {res.answer}\n  note: {res.note}")
    for v, a, b, s in res.timeline:
        print(f"    {a}-{b or 'now'}  {v}  ({s})")
    print("  status_at(1980):", res.status_at(1980), "| status_at(2000):", res.status_at(2000))
    forum = claims + [Claim("Sanduleak -69 202", "status", "intact blue supergiant", "forum", 2015, valid_from=2015)]
    res2 = r.resolve(forum)
    print(f"  with a 2015 forum post: {res2.method}: {res2.answer} ({res2.note})")


if __name__ == "__main__":
    main()
