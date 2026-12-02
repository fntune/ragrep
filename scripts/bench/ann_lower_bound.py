#!/usr/bin/env python3
"""In-process ANN LOWER BOUND on ragrep's exported vectors (no HTTP, no BM25, no RRF).

NOT product-equivalent: it times raw top-k vector search only, on the same
embeddings.bin a ragrep flat index writes (raw little-endian f32, n x dim).
Needs numpy, faiss-cpu, hnswlib (e.g. `uv venv && uv pip install numpy faiss-cpu hnswlib`).

  python3 ann_lower_bound.py --emb PATH/embeddings.bin --dim 1024 --out ann.json
"""
import argparse
import json
import os
import sys
import time
from collections.abc import Callable

import faiss
import hnswlib
import numpy as np

def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs); return xs[min(len(xs) - 1, max(0, int(round(p / 100 * len(xs) + 0.5)) - 1))]

def lat(fn: Callable[[np.ndarray], object], qs: np.ndarray) -> dict[str, float]:
    t = []
    for q in qs:
        s = time.perf_counter(); fn(q); t.append((time.perf_counter() - s) * 1000)
    return {"p50_ms": round(pct(t, 50), 3), "p95_ms": round(pct(t, 95), 3), "p99_ms": round(pct(t, 99), 3)}

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True); ap.add_argument("--dim", type=int, default=1024)
ap.add_argument("--queries", type=int, default=1000); ap.add_argument("-k", type=int, default=10)
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--out", required=True)
a = ap.parse_args()
faiss.omp_set_num_threads(a.threads)
x = np.fromfile(a.emb, dtype="<f4").reshape(-1, a.dim)
n = len(x)
if not 1 <= a.queries <= n:
    ap.error(f"--queries must be between 1 and the number of vectors ({n}), got {a.queries}")
if not 1 <= a.k <= n:
    ap.error(f"-k must be between 1 and the number of vectors ({n}), got {a.k}")
rng = np.random.default_rng(0)
qs = x[rng.choice(n, a.queries, replace=False)].copy()
qs += rng.normal(0, 0.01, qs.shape).astype("f4")  # perturb so queries aren't exact hits
rows = []
flat = faiss.IndexFlatIP(a.dim); s = time.perf_counter(); flat.add(x); fb = time.perf_counter() - s
r = lat(lambda q: flat.search(q[None], a.k), qs)
rows.append({"engine": "faiss IndexFlatIP (exact)", "build_s": round(fb, 2), **r})
h = hnswlib.Index(space="ip", dim=a.dim); h.init_index(max_elements=n, ef_construction=200, M=16)
h.set_num_threads(os.cpu_count()); s = time.perf_counter(); h.add_items(x); hb = time.perf_counter() - s
h.set_ef(512); h.set_num_threads(a.threads)
r = lat(lambda q: h.knn_query(q[None], k=a.k), qs)
_, gt = flat.search(qs, a.k); hl, _ = h.knn_query(qs, k=a.k)
recall = float(np.mean([len(set(gt[i]) & set(hl[i])) / a.k for i in range(len(qs))]))
rows.append({"engine": "hnswlib M=16 efC=200 ef=512", "build_s": round(hb, 2), "recall_at_k": round(recall, 4), **r})
out = {"chunks": n, "dim": a.dim, "k": a.k, "queries": a.queries, "threads": a.threads,
       "note": "in-process lower bound, single query at a time, no HTTP/BM25/RRF; not product-equivalent", "rows": rows}
report = json.dumps(out, indent=2) + "\n"
with open(a.out, "w", encoding="utf-8") as output:
    output.write(report)
sys.stdout.write(report)
