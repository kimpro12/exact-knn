#!/usr/bin/env python3
"""Plot real benchmark results from bench/results.csv (CPU_EVAL_SPEC F).

Produces:
  bench/fig_latency.png       end-to-end median latency per workload (one panel each)
  bench/fig_speedup.png       end-to-end speedup vs CPU (median CPU / median mode)
  bench/fig_breakdown_v2.png  V2 end-to-end split into CUDA-event components + host overhead
and prints the median table used in the report.

Usage: python3 scripts/plot.py [bench/results.csv] [output_dir]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REQUIRED = ["mode", "N", "D", "k", "seed", "repeat", "run_index", "end_to_end_ms", "h2d_ms",
            "distance_ms", "topk_ms", "d2h_ms", "verified", "gpu_name", "notes"]
# Spec modes first, then the extensions (also hatched, as a secondary non-color cue).
MODES = ["cpu", "gpu_v1", "gpu_v2", "gpu_v1_opt", "gpu_v2_opt", "cpu_mt"]
LABEL = {"cpu": "V0 CPU", "gpu_v1": "V1 GPU dist + CPU top-k", "gpu_v1_opt": "V1-opt (extension)",
         "gpu_v2": "V2 full GPU",
         "gpu_v2_opt": "V2-opt (extension)", "cpu_mt": "CPU multithreaded (extension)"}
TICK = {"cpu": "V0\nCPU", "gpu_v1": "V1\nGPU+CPU", "gpu_v1_opt": "V1-opt\n(ext.)", "gpu_v2": "V2\nfull GPU", "gpu_v2_opt": "V2-opt\n(ext.)", "cpu_mt": "CPU-MT\n(ext.)"}

# Reference categorical palette (light mode), fixed slot order; validated with the
# dataviz validator. Low-contrast slots are always direct-labeled.
SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Color follows the mode (entity), never its position; V1-opt takes slot 5 (magenta).
COLOR = {"cpu": "#2a78d6", "gpu_v1": "#eb6834", "gpu_v1_opt": "#e87ba4", "gpu_v2": "#1baf7a", "gpu_v2_opt": "#eda100",
         "cpu_mt": "#6250d6"}
PARTS = [("h2d_ms", "H2D copy X,q", "#2a78d6"), ("distance_ms", "distance kernel", "#eb6834"),
         ("topk_ms", "top-k kernels", "#1baf7a"), ("d2h_ms", "D2H k results", "#eda100"),
         ("host_ms", "host: validate, alloc, launch", "#e87ba4")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def hatch_for(mode):
    return "///" if mode.endswith("_opt") or mode == "cpu_mt" else None


def column(ax, x, h, width, color, hatch=None):
    ax.bar(x, h, width, color=color, linewidth=0, hatch=hatch, edgecolor=SURFACE)


def fmt_ms(v):
    return f"{v:.3g} ms" if v < 10 else f"{v:.1f} ms"


def load(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        sys.exit(f"error: {path} is missing columns {missing}")
    df = df[df["mode"].isin(MODES) & (df["verified"] != "skip")].copy()
    if df.empty:
        sys.exit("error: no measured GPU/CPU rows (all SKIP?) - nothing to plot")
    bad = df[df["verified"] != "yes"]
    if not bad.empty:
        print(f"warning: {len(bad)} run(s) failed verification; they are still plotted", file=sys.stderr)
    return df


def medians(df):
    g = df.groupby(["N", "D", "k", "mode"], sort=False)
    m = g[["end_to_end_ms", "h2d_ms", "distance_ms", "topk_ms", "d2h_ms"]].median()
    m["runs"] = g.size()
    return m.reset_index()


def wl(r):
    return f"N={r.N:,}  D={r.D}  k={r.k}"


def main():
    csv = sys.argv[1] if len(sys.argv) > 1 else "bench/results.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(csv) or "."
    med = medians(load(csv))
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE})

    main_wl = [(10000, 32, 10), (100000, 64, 10), (1000000, 128, 10)]
    rows = [w for w in main_wl if ((med.N == w[0]) & (med.D == w[1]) & (med.k == w[2])).any()]
    modes = [m for m in MODES if (med["mode"] == m).any()]
    gpu_modes = [m for m in modes if m != "cpu"]

    # Table (stdout)
    print(f"{'workload':<26}{'mode':<26}{'median e2e ms':>14}{'h2d':>9}{'dist':>8}{'topk':>8}{'d2h':>8}{'runs':>6}")
    for _, r in med.iterrows():
        gpu = r["mode"] != "cpu"
        cols = "".join(f"{r[c]:>8.3f}" if gpu else f"{'-':>8}" for c in ["distance_ms", "topk_ms", "d2h_ms"])
        h2d = f"{r['h2d_ms']:>9.3f}" if gpu else f"{'-':>9}"
        print(f"{wl(r):<26}{LABEL[r['mode']]:<26}{r['end_to_end_ms']:>14.3f}{h2d}{cols}{r['runs']:>6}")

    def pick(n, d, k, mode):
        s = med[(med.N == n) & (med.D == d) & (med.k == k) & (med["mode"] == mode)]
        return s.iloc[0] if len(s) else None

    # 1) Latency: small multiples, each panel its own linear scale.
    fig, axes = plt.subplots(1, len(rows), figsize=(1.4 * len(modes) * len(rows), 4.2))
    axes = axes if len(rows) > 1 else [axes]
    for ax, (n, d, k) in zip(axes, rows):
        style(ax)
        vals = [pick(n, d, k, m) for m in modes]
        top = max(v["end_to_end_ms"] for v in vals if v is not None)
        for i, (m, v) in enumerate(zip(modes, vals)):
            if v is None:
                continue
            column(ax, i, v["end_to_end_ms"], 0.5, COLOR[m], hatch_for(m))
            ax.text(i, v["end_to_end_ms"] + top * 0.02, fmt_ms(v["end_to_end_ms"]), ha="center", va="bottom",
                    color=TEXT, fontsize=9)
        ax.set_xticks(range(len(modes)), [TICK[m] for m in modes])
        ax.set_ylim(0, top * 1.15)
        ax.set_title(f"N={n:,}, D={d}, k={k}", color=TEXT, fontsize=10, loc="left")
        ax.set_ylabel("End-to-end latency (ms)")
    fig.suptitle("End-to-end latency (ms), median of runs - lower is better", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_latency.png"), dpi=150)
    plt.close(fig)

    # 2) Speedup vs CPU (end-to-end medians).
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    style(ax)
    w = 0.6 / len(gpu_modes)
    ymax = 0
    for j, (n, d, k) in enumerate(rows):
        c = pick(n, d, k, "cpu")
        for i, m in enumerate(gpu_modes):
            v = pick(n, d, k, m)
            if c is None or v is None:
                continue
            s = c["end_to_end_ms"] / v["end_to_end_ms"]
            ymax = max(ymax, s)
            x = j + (i - (len(gpu_modes) - 1) / 2) * (w + 0.03)
            column(ax, x, s, w, COLOR[m], hatch_for(m))
            ax.text(x, s + 0.02, f"{s:.2f}x", ha="center", va="bottom", color=TEXT, fontsize=9)
    ax.axhline(1.0, color=TEXT2, linewidth=1)
    ax.text(-0.45, 1.02, "1x = same as CPU", ha="left", va="bottom", color=TEXT2, fontsize=8)
    ax.set_xticks(range(len(rows)), [f"N={n:,}\nD={d}, k={k}" for n, d, k in rows])
    ax.set_ylim(0, max(1.5, ymax * 1.4))
    ax.set_ylabel("Speedup vs CPU (x)")
    ax.set_title("Speedup vs CPU (median CPU / median mode, end-to-end) - higher is better",
                 color=TEXT, fontsize=10, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COLOR[m], hatch=hatch_for(m), edgecolor=SURFACE, linewidth=0)
               for m in gpu_modes]
    ax.legend(handles, [LABEL[m] for m in gpu_modes], frameon=False, loc="upper left", ncol=min(len(gpu_modes), 2),
              labelcolor=TEXT, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_speedup.png"), dpi=150)
    plt.close(fig)

    # 3) V2 breakdown as share of end-to-end (horizontal stacked, 2px-ish surface gaps).
    v2 = [(n, d, k, pick(n, d, k, "gpu_v2")) for n, d, k in rows if pick(n, d, k, "gpu_v2") is not None]
    if v2:
        fig, ax = plt.subplots(figsize=(9, 0.9 * len(v2) + 1.6))
        style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=GRID, linewidth=1)
        for y, (n, d, k, r) in enumerate(v2):
            parts = {p: r[p] for p, _, _ in PARTS[:-1]}
            parts["host_ms"] = max(0.0, r["end_to_end_ms"] - sum(parts.values()))
            left = 0.0
            for p, _, col in PARTS:
                share = 100 * parts[p] / r["end_to_end_ms"]
                ax.barh(y, share, left=left, height=0.45, color=col, edgecolor=SURFACE, linewidth=1.5)
                if share >= 7:
                    ax.text(left + 1, y, f"{share:.0f}%", va="center", ha="left", color="#0b0b0b", fontsize=8)
                left += share
            ax.text(101, y, fmt_ms(r["end_to_end_ms"]), va="center", ha="left", color=TEXT2, fontsize=9)
        ax.set_yticks(range(len(v2)), [f"N={n:,}, D={d}, k={k}" for n, d, k, _ in v2])
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xlabel("Share of V2 end-to-end latency (%)")
        ax.set_title("Where V2 time goes (CUDA-event components; host = end-to-end minus components)",
                     color=TEXT, fontsize=10, loc="left")
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS]
        ax.legend(handles, [l for _, l, _ in PARTS], frameon=False, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.45, -0.28), labelcolor=TEXT, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_breakdown_v2.png"), dpi=150)
        plt.close(fig)

    print(f"figures written to {out}/fig_latency.png, fig_speedup.png, fig_breakdown_v2.png")


if __name__ == "__main__":
    main()
