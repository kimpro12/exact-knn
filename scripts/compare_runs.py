#!/usr/bin/env python3
"""Compare two full result directories (e.g. the published run and a reproduction run).

Usage: python3 scripts/compare_runs.py <reference_dir> <reproduction_dir> > <reproduction_dir>/REPRO_CHECK.md
Checks correctness artefacts exactly and timing medians as ratios, and re-evaluates the
qualitative conclusions on the reproduction data.
"""
import collections
import os
import sys

import pandas as pd


def spec_medians(d):
    df = pd.read_csv(os.path.join(d, "results.csv"))
    df = df[df["verified"] == "yes"]
    return df.groupby(["mode", "N", "D", "k"]).end_to_end_ms.median()


def resident_medians(d):
    df = pd.read_csv(os.path.join(d, "resident", "results_resident.csv"))
    df = df[df["verified"] == "yes"]
    return df.groupby(["mode", "N", "D", "Q"]).total_ms.median()


def exact_ok(d):
    rows = collections.defaultdict(list)
    for line in open(os.path.join(d, "review", "exact_grid_1m.txt")):
        if not line.startswith("#"):
            m, i, dd = line.split()
            rows[m].append((i, dd))
    return len(rows), all(v == rows["cpu"] for v in rows.values()), rows["cpu"]


def main():
    ref, rep = sys.argv[1], sys.argv[2]
    out = [f"# Kiểm tra tái lập: `{rep}` so với `{ref}`", "",
           "Sinh tự động bởi `scripts/compare_runs.py`. Lần chạy tái lập dùng `scripts/reproduce_all.sh` trên cùng "
           "loại máy, chạy lại từ đầu ở một thời điểm khác.", "", "## Tính đúng (phải khớp tuyệt đối)", "",
           "| Kiểm tra | Bản công bố | Bản tái lập |", "|---|---|---|"]
    for name, f in [("--verify", "verify_gpu.txt")]:
        a = open(os.path.join(ref, f)).read().strip().splitlines()[-1]
        b = open(os.path.join(rep, f)).read().strip().splitlines()[-1]
        out.append(f"| {name} | `{a}` | `{b}` |")
    vr = [(pd.read_csv(os.path.join(d, "results.csv")).verified == "no").sum() for d in (ref, rep)]
    out.append(f"| Số lần chạy benchmark có `verified=no` | {vr[0]} | {vr[1]} |")
    san = []
    for d in (ref, rep):
        lines = [l for l in open(os.path.join(d, "sanitizer.txt")) if "rc=" in l]
        san.append(f"{sum('rc=0' in l for l in lines)}/{len(lines)} sạch")
    out.append(f"| compute-sanitizer | {san[0]} (spec modes) | {san[1]} (spec + resident) |")
    ea, eb = exact_ok(ref), exact_ok(rep)
    out.append(f"| Exact ở N=1M (grid, k=32) | {ea[0]} mode trùng nhau: {ea[1]} | {eb[0]} mode trùng nhau: {eb[1]}; "
               f"cùng kết quả với bản công bố: {ea[2] == eb[2]} |")

    a, b = spec_medians(ref), spec_medians(rep)
    out += ["", "## Thời gian benchmark spec (median end-to-end, ms)", "",
            "| Workload | Mode | Công bố | Tái lập | Tái lập / công bố |", "|---|---|---:|---:|---:|"]
    ratios = []
    for key in sorted(set(a.index) & set(b.index), key=lambda t: (t[1], t[2], t[3], t[0])):
        mode, n, d, k = key
        r = b[key] / a[key]
        ratios.append((mode, r))
        out.append(f"| N={n:,} D={d} k={k} | {mode} | {a[key]:.3f} | {b[key]:.3f} | {r:.3f} |")
    gpu = [r for m, r in ratios if m.startswith("gpu")]
    cpu = [r for m, r in ratios if m == "cpu"]
    mt = [r for m, r in ratios if m == "cpu_mt"]
    out += ["", f"Tỉ lệ tái lập/công bố: GPU modes {min(gpu):.3f}–{max(gpu):.3f}; V0 {min(cpu):.3f}–{max(cpu):.3f}; "
                f"CPU-MT {min(mt):.3f}–{max(mt):.3f}.", ""]

    ra, rb = resident_medians(ref), resident_medians(rep)
    out += ["## Kịch bản resident (median ms mỗi query)", "", "| Workload | Mode | Q | Công bố | Tái lập | Tỉ lệ |",
            "|---|---|---:|---:|---:|---:|"]
    for key in sorted(set(ra.index) & set(rb.index), key=lambda t: (t[1], t[3], t[0])):
        mode, n, d, q = key
        if mode not in ("cpu_batch", "gpu_resident", "cpu_mt_loop"):
            continue
        out.append(f"| N={n:,} D={d} | {mode} | {q} | {ra[key] / q:.4f} | {rb[key] / q:.4f} | {rb[key] / ra[key]:.3f} |")

    # Qualitative conclusions re-evaluated on the reproduction run.
    s = b
    sc = pd.read_csv(os.path.join(rep, "review", "scaling.csv"))
    sc = sc[sc.verified == "yes"].groupby(["mode", "N"]).end_to_end_ms.median()
    rs = rb
    N3 = [(10000, 32, 10), (100000, 64, 10), (1000000, 128, 10)]
    checks = [
        ("V2 nhanh hơn V1 ở N ≥ 100k", all(s[("gpu_v2", n, d, k)] < s[("gpu_v1", n, d, k)] for n, d, k in N3[1:])),
        ("V2-opt nhanh hơn V2 ở cả 3 workload", all(s[("gpu_v2_opt", n, d, k)] < s[("gpu_v2", n, d, k)] for n, d, k in N3)),
        ("V2 nhanh hơn V0 khi N ≥ 10k (quét N, D=128)",
         all(sc[("gpu_v2", n)] < sc[("cpu", n)] for n in sorted(set(i[1] for i in sc.index)) if n >= 10000)),
        ("CPU-MT nhanh hơn mọi mode GPU spec ở 100k và 1M",
         all(s[("cpu_mt", n, d, k)] < min(s[(m, n, d, k)] for m in ("gpu_v1", "gpu_v2", "gpu_v1_opt", "gpu_v2_opt"))
             for n, d, k in N3[1:])),
        ("GPU resident nhanh hơn CPU tốt nhất ở mọi Q đã đo",
         all(rs[("gpu_resident", n, d, q)] < min(rs.get(("cpu_batch", n, d, q), 1e18), rs.get(("cpu_mt_loop", n, d, q), 1e18))
             for (m, n, d, q) in rs.index if m == "gpu_resident")),
    ]
    out += ["", "## Các kết luận định tính, kiểm tra lại trên dữ liệu tái lập", "", "| Kết luận | Giữ nguyên? |",
            "|---|---|"]
    out += [f"| {c} | {'có' if ok else '**KHÔNG**'} |" for c, ok in checks]
    print("\n".join(out))


if __name__ == "__main__":
    main()
