#!/usr/bin/env python3
"""Build the V0/V1/V2 comparison tables (Markdown) from the real benchmark CSVs.

Usage: python3 scripts/make_table.py [bench/results] > bench/results/comparison.md
Each subdirectory of the results dir with a results.csv is one machine (e.g. pcie_x4, pcie_x16).
"""
import os
import sys

import pandas as pd

MODES = ["cpu", "gpu_v1", "gpu_v2", "gpu_v1_opt", "gpu_v2_opt", "cpu_mt"]
NAME = {"cpu": "V0 CPU", "gpu_v1": "V1", "gpu_v2": "V2", "gpu_v1_opt": "V1-opt*", "gpu_v2_opt": "V2-opt*",
        "cpu_mt": "CPU-MT*"}


def fmt_ms(v):
    return f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")


def machine_tables(name, df):
    df = df[df["mode"].isin(MODES) & (df["verified"] == "yes")]
    med = df.groupby(["N", "D", "k", "mode"])[["end_to_end_ms", "h2d_ms", "distance_ms", "topk_ms",
                                               "d2h_ms"]].median()
    runs = df.groupby(["N", "D", "k", "mode"]).size()
    modes = [m for m in MODES if m in set(df["mode"])]
    out = [f"### {name}", ""]

    # End-to-end median latency + speedup vs V0.
    head = "| Workload | " + " | ".join(f"{NAME[m]} (ms)" for m in modes) + " | " + \
           " | ".join(f"Speedup {NAME[m]}" for m in modes if m != "cpu") + " |"
    out += [head, "|---|" + "---:|" * (2 * len(modes) - 1)]
    for (n, d, k), _ in med.groupby(level=[0, 1, 2], sort=True):
        if (n, d, k, "cpu") not in med.index:
            continue
        cpu = med.loc[(n, d, k, "cpu"), "end_to_end_ms"]
        cells = [fmt_ms(med.loc[(n, d, k, m), "end_to_end_ms"]) if (n, d, k, m) in med.index else "—" for m in modes]
        sp = []
        for m in modes:
            if m == "cpu":
                continue
            sp.append(f"{cpu / med.loc[(n, d, k, m), 'end_to_end_ms']:.2f}×" if (n, d, k, m) in med.index else "—")
        out.append(f"| N={n:,}, D={d}, k={k} | " + " | ".join(cells) + " | " + " | ".join(sp) + " |")
    out.append("")

    # GPU modes against the stronger multithreaded CPU reference.
    if "cpu_mt" in modes:
        gm = [m for m in modes if m.startswith("gpu")]
        out += ["So với CPU đa luồng (median(CPU-MT) / median(mode); > 1 nghĩa là GPU nhanh hơn):", "",
                "| Workload | CPU-MT* (ms) | " + " | ".join(f"{NAME[m]} vs CPU-MT" for m in gm) + " |",
                "|---|---:|" + "---:|" * len(gm)]
        for (n, d, k), _ in med.groupby(level=[0, 1, 2], sort=True):
            if (n, d, k, "cpu_mt") not in med.index:
                continue
            mt = med.loc[(n, d, k, "cpu_mt"), "end_to_end_ms"]
            cells = [f"{mt / med.loc[(n, d, k, m), 'end_to_end_ms']:.2f}×" if (n, d, k, m) in med.index else "—"
                     for m in gm]
            out.append(f"| N={n:,}, D={d}, k={k} | {fmt_ms(mt)} | " + " | ".join(cells) + " |")
        out.append("")

    # Component breakdown (CUDA events) for the largest workload.
    n, d, k = max(set(zip(df["N"], df["D"], df["k"])))
    out += [f"Thành phần trên GPU, N={n:,}, D={d}, k={k} (CUDA events, median, ms):", "",
            "| Mode | H2D | distance | top-k GPU | D2H | end-to-end | phần còn lại (host + CPU top-k) |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for m in modes:
        if not m.startswith("gpu") or (n, d, k, m) not in med.index:
            continue
        r = med.loc[(n, d, k, m)]
        rest = r["end_to_end_ms"] - (r["h2d_ms"] + r["distance_ms"] + r["topk_ms"] + r["d2h_ms"])
        dist = "(trong H2D)" if m.endswith("_opt") else fmt_ms(r["distance_ms"])
        topk = "— (CPU)" if m in ("gpu_v1", "gpu_v1_opt") else fmt_ms(r["topk_ms"])
        out.append(f"| {NAME[m]} | {fmt_ms(r['h2d_ms'])} | {dist} | {topk} | {fmt_ms(r['d2h_ms'])} | "
                   f"{fmt_ms(r['end_to_end_ms'])} | {fmt_ms(rest)} |")
    out += ["", f"Số lần đo mỗi ô: {int(runs.min())}–{int(runs.max())} (median).", ""]
    return out


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "bench/results"
    lines = ["# So sánh V0 / V1 / V2 (sinh tự động từ CSV thật bằng scripts/make_table.py)", "",
             "Speedup = median(V0) / median(mode), end-to-end. `*` = bản mở rộng ngoài spec, báo cáo riêng: "
             "V1-opt/V2-opt (pipeline pinned + bộ nhớ cache), CPU-MT (CPU đa luồng, mọi luồng phần cứng).", ""]
    for sub in sorted(os.listdir(root), key=lambda s: (len(s), s)):
        csv = os.path.join(root, sub, "results.csv")
        if os.path.isfile(csv):
            lines += machine_tables(f"Máy {sub.replace('pcie_', 'PCIe ')}", pd.read_csv(csv))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
