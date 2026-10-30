#!/usr/bin/env python3
"""External reference: FAISS exact flat search (IndexFlatL2) on CPU and GPU, same data/queries.

FAISS is NOT used by any of our implementations; it is only a well-known yardstick for
"is our CPU counterpart weak?" and "how does our resident GPU code compare to a library?".
Data is regenerated with the same splitmix64 generator as src/datagen.hpp (checked below
against a known neighbour from our own GPU run).

Usage: python3 bench/faiss_compare.py <out.csv> [repeat=5] [queries=1,10,100,1000]
"""
import sys
import time

import faiss
import numpy as np

GOLDEN, C1, C2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def uniform(count, seed):
    """Bit-identical to knn::datagen::uniform (splitmix64 -> 24-bit float in [-1, 1))."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (np.arange(1, count + 1, dtype=np.uint64) * GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * C1
        z = (z ^ (z >> np.uint64(27))) * C2
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(40)).astype(np.float32) * np.float32(1.0 / 16777216.0)
    return (np.float32(2.0) * u - np.float32(1.0)).astype(np.float32)


def exact_topk(X, q, k):
    d = ((X.astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
    idx = np.lexsort((np.arange(len(d)), d))[:k]
    return idx, d[idx]


def main():
    out = sys.argv[1]
    repeat = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    qs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,10,100,1000").split(",")]
    seed, k = 42, 10
    threads = faiss.omp_get_max_threads()
    res = faiss.StandardGpuResources()
    rows = ["mode,N,D,k,Q,run_index,total_ms,per_query_ms,recall_at_k_first3,notes"]
    for N, D in [(100000, 64), (1000000, 128)]:
        X = uniform(N * D, seed * 2 + 1).reshape(N, D)
        if N == 1000000:  # generator check against our resident GPU output for seed 42
            q0 = uniform(D, seed * 2 + 2)
            idx, _ = exact_topk(X, q0, 2)
            assert list(idx) == [374041, 959426], f"datagen mismatch: {idx}"
        cpu = faiss.IndexFlatL2(D)
        cpu.add(X)
        t0 = time.perf_counter()
        gpu = faiss.index_cpu_to_gpu(res, 0, cpu)
        build_ms = (time.perf_counter() - t0) * 1e3
        rows.append(f"faiss_gpu_build,{N},{D},{k},0,0,{build_ms:.4f},,,one-time upload (index_cpu_to_gpu)")
        print(f"N={N} D={D}: FAISS GPU index build {build_ms:.1f} ms; CPU threads={threads}")
        for Q in qs:
            Qm = uniform(Q * D, seed * 2 + 2).reshape(Q, D)
            refs = [exact_topk(X, Qm[i], k)[0] for i in range(min(Q, 3))]
            for name, index in [("faiss_cpu", cpu), ("faiss_gpu", gpu)]:
                index.search(Qm, k)  # warm-up
                times = []
                for r in range(repeat):
                    t0 = time.perf_counter()
                    _, I = index.search(Qm, k)
                    ms = (time.perf_counter() - t0) * 1e3
                    times.append(ms)
                    recall = np.mean([len(set(I[i]) & set(refs[i])) / k for i in range(len(refs))])
                    rows.append(f"{name},{N},{D},{k},{Q},{r},{ms:.4f},{ms / Q:.5f},{recall:.3f},"
                                f"IndexFlatL2 exact; threads={threads}")
                med = sorted(times)[len(times) // 2]
                print(f"N={N:<8} D={D:<4} Q={Q:<5} {name:<10} total {med:10.3f} ms  per query {med / Q:9.4f} ms  "
                      f"recall@{k} {recall:.3f}")
    with open(out, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
