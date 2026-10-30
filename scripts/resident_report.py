#!/usr/bin/env python3
"""Table + figure for the resident/batched extension from its real CSV.

Usage: python3 scripts/resident_report.py <results_resident.csv> <out_dir>
Writes <out_dir>/resident.md and <out_dir>/fig_resident.png.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODES = ["cpu_mt_loop", "cpu_batch", "gpu_v2_opt_loop", "gpu_resident_threadrow", "gpu_resident"]
LABEL = {"cpu_mt_loop": "CPU-MT, 1 call per query", "cpu_batch": "CPU batch (AVX2, all threads)",
         "gpu_v2_opt_loop": "GPU V2-opt, X re-uploaded per query",
         "gpu_resident_threadrow": "GPU resident, spec thread-per-row kernel",
         "gpu_resident": "GPU resident, coalesced/tiled kernel"}
SHORT = {"cpu_mt_loop": "CPU-MT loop", "cpu_batch": "CPU batch", "gpu_v2_opt_loop": "V2-opt loop",
         "gpu_resident_threadrow": "GPU res. (thread-row)", "gpu_resident": "GPU resident"}
# Validated adjacent order (dataviz validator); CPU modes hatched as a non-color cue.
COLOR = {"cpu_mt_loop": "#6250d6", "cpu_batch": "#008300", "gpu_v2_opt_loop": "#eda100",
         "gpu_resident_threadrow": "#e34948", "gpu_resident": "#1baf7a"}
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def fmt(v):
    return f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")


def main():
    csv, out = sys.argv[1], sys.argv[2]
    df = pd.read_csv(csv)
    bad = df[(df["verified"] != "yes") & (df["mode"] != "gpu_index_build") & (df["verified"] != "skip")]
    if len(bad):
        print(f"warning: {len(bad)} unverified rows", file=sys.stderr)
    runs = df[df["mode"].isin(MODES) & (df["verified"] == "yes")]
    med = runs.groupby(["N", "D", "k", "Q", "mode"])["total_ms"].median()
    build = df[df["mode"] == "gpu_index_build"].groupby(["N", "D"])["total_ms"].median()

    lines = ["# Kịch bản mở rộng: X thường trú trên GPU + batch query (số đo thật, sinh bởi scripts/resident_report.py)",
             "",
             "Mỗi ô là **thời gian trung bình cho một query** (ms) = median(tổng thời gian trả lời Q query) / Q, "
             "end-to-end bằng steady_clock. X đã nằm sẵn ở bộ nhớ của bên xử lý (RAM cho CPU, VRAM cho "
             "`gpu_resident*`); thời gian nạp X lên GPU một lần ghi riêng. Mọi lần chạy được verify với V0 và "
             "cpu_batch. `—` = không đo (vòng lặp từng query với Q=1000 quá lâu).", ""]
    for (n, d), b in build.items():
        lines.append(f"- N={n:,}, D={d}: nạp X lên GPU một lần (`GpuIndex` build) = **{fmt(b)} ms**")
    lines.append("")
    for (n, d, k), grp in med.groupby(level=[0, 1, 2]):
        qs = sorted({q for (_, _, _, q, _) in grp.index})
        lines += [f"### N={n:,}, D={d}, k={k}", "",
                  "| Mode | " + " | ".join(f"Q={q}" for q in qs) + " |", "|---|" + "---:|" * len(qs)]
        for m in MODES:
            cells = [fmt(grp[(n, d, k, q, m)] / q) if (n, d, k, q, m) in grp.index else "—" for q in qs]
            lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        # Headline: against whichever CPU mode is fastest in that column (fair comparison).
        best = []
        for q in qs:
            cpu = [grp[(n, d, k, q, m)] for m in ("cpu_mt_loop", "cpu_batch") if (n, d, k, q, m) in grp.index]
            best.append(f"**{min(cpu) / grp[(n, d, k, q, 'gpu_resident')]:.1f}×**")
        lines.append("| **Speedup GPU resident so với CPU nhanh nhất** | " + " | ".join(best) + " |")
        for ref in ["cpu_batch", "cpu_mt_loop"]:
            cells = [f"{grp[(n, d, k, q, ref)] / grp[(n, d, k, q, 'gpu_resident')]:.1f}×"
                     if (n, d, k, q, ref) in grp.index and (n, d, k, q, "gpu_resident") in grp.index else "—" for q in qs]
            lines.append(f"| Speedup GPU resident so với {SHORT[ref]} | " + " | ".join(cells) + " |")
        cells = [f"{grp[(n, d, k, q, 'gpu_resident_threadrow')] / grp[(n, d, k, q, 'gpu_resident')]:.1f}×"
                 for q in qs]
        lines.append("| Kernel coalesced/tiled so với kernel thread-per-row | " + " | ".join(cells) + " |")
        if (n, d) in build.index and (n, d, k, 1, "cpu_mt_loop") in grp.index:
            gain = grp[(n, d, k, 1, "cpu_mt_loop")] - grp[(n, d, k, 1, "gpu_resident")]
            lines += ["", f"Hoà vốn: mỗi query nhanh hơn CPU-MT {fmt(gain)} ms, nên thời gian nạp X "
                          f"({fmt(build[(n, d)])} ms) được bù lại sau khoảng **{build[(n, d)] / gain:.0f} query**."]
        lines.append("")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "resident.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    groups = list(med.groupby(level=[0, 1, 2]))
    fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 4.6))
    axes = axes if len(groups) > 1 else [axes]
    for ax, ((n, d, k), grp) in zip(axes, groups):
        qs = sorted({q for (_, _, _, q, _) in grp.index})
        w = 0.16
        for i, m in enumerate(MODES):
            for j, q in enumerate(qs):
                if (n, d, k, q, m) not in grp.index:
                    continue
                v = grp[(n, d, k, q, m)] / q
                x = j + (i - 2) * (w + 0.01)
                ax.bar(x, v, w, color=COLOR[m], hatch="///" if m.startswith("cpu") else None, edgecolor=SURFACE,
                       linewidth=0)
                ax.text(x, v * 1.08, fmt(v), ha="center", va="bottom", fontsize=6.5, color=TEXT, rotation=90)
        ax.set_yscale("log")
        ax.set_xticks(range(len(qs)), [f"Q = {q}" for q in qs])
        ax.set_ylabel("Time per query (ms, log scale)")
        ax.set_title(f"N={n:,}, D={d}, k={k}", loc="left", fontsize=10, color=TEXT)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=TEXT2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 4)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[m], hatch="///" if m.startswith("cpu") else None,
                             edgecolor=SURFACE, linewidth=0) for m in MODES]
    fig.legend(handles, [LABEL[m] for m in MODES], ncol=3, frameon=False, loc="lower center", fontsize=8,
               labelcolor=TEXT)
    fig.suptitle("Resident/batched extension: time per query, end-to-end median - lower is better", x=0.01,
                 ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(out, "fig_resident.png"), dpi=150)
    print(f"wrote {out}/resident.md and {out}/fig_resident.png")


if __name__ == "__main__":
    main()
