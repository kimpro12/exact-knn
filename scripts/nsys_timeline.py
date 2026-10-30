#!/usr/bin/env python3
"""Timeline of ONE API call from an Nsight Systems trace (nsys profile --trace=cuda).

  extract <trace.sqlite> <out.csv>   last call's memcpy + kernel events (stdlib only)
  plot <out.png> <label=events.csv>... Gantt chart, one panel per trace, shared time axis

The last call is everything that starts after the second-to-last device-to-host copy ends
(each knn_* call ends with a D2H), so run the profiled command with --warmup >= 1.
"""
import csv
import sqlite3
import sys


def extract(db_path, out_csv):
    db = sqlite3.connect(db_path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ev = []
    for start, end, stream, kind, nbytes in db.execute(
            "SELECT start, end, streamId, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"):
        label = {1: "H2D", 2: "D2H"}.get(kind, f"copy{kind}")
        ev.append((start, end, stream, "copy", label, nbytes))
    for start, end, stream, name in db.execute(
            "SELECT start, end, streamId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        ev.append((start, end, stream, "kernel", names.get(name, str(name)), 0))
    ev.sort()
    d2h_ends = [e[1] for e in ev if e[4] == "D2H"]
    if len(d2h_ends) < 2:
        sys.exit("need >= 2 calls in the trace (use --warmup 1)")
    cut = d2h_ends[-2]
    last = [e for e in ev if e[0] >= cut]
    t0 = min(e[0] for e in last)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_ms", "end_ms", "stream", "type", "name", "bytes"])
        for s, e, st, ty, nm, b in last:
            w.writerow([f"{(s - t0) / 1e6:.4f}", f"{(e - t0) / 1e6:.4f}", st, ty, nm, b])
    print(f"{out_csv}: {len(last)} events, span {(max(e[1] for e in last) - t0) / 1e6:.2f} ms")


def plot(out_png, specs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, text, text2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    color = {"H2D": "#2a78d6", "distance": "#eb6834", "topk": "#1baf7a", "D2H": "#eda100"}
    label = {"H2D": "H2D copy", "distance": "distance kernel", "topk": "top-k kernels", "D2H": "D2H copy"}

    def cat(row):
        if row["type"] == "copy":
            return row["name"]
        return "topk" if "topk" in row["name"] else "distance"

    traces = []
    for spec in specs:
        name, path = spec.split("=", 1)
        with open(path) as f:
            traces.append((name, list(csv.DictReader(f))))
    span = max(float(r["end_ms"]) for _, rows in traces for r in rows)

    fig, axes = plt.subplots(len(traces), 1, figsize=(10, 1.9 * len(traces) + 0.9), sharex=True)
    axes = axes if len(traces) > 1 else [axes]
    for ax, (name, rows) in zip(axes, traces):
        streams = sorted({r["stream"] for r in rows}, key=int)
        lanes = [(s, kind) for s in streams for kind in ("copy", "kernel")
                 if any(r["stream"] == s and r["type"] == kind for r in rows)]
        for y, (s, kind) in enumerate(lanes):
            for r in rows:
                if r["stream"] == s and r["type"] == kind:
                    a, b = float(r["start_ms"]), float(r["end_ms"])
                    ax.barh(y, max(b - a, span * 0.0015), left=a, height=0.6, color=color[cat(r)], linewidth=0)
        ax.set_yticks(range(len(lanes)), [f"stream {s} · {'copies' if k == 'copy' else 'kernels'}" for s, k in lanes],
                      fontsize=8, color=text2)
        ax.invert_yaxis()
        end = max(float(r["end_ms"]) for r in rows)
        ax.set_title(f"{name}: GPU activity of one call, {end:.1f} ms from first to last GPU op", loc="left",
                     fontsize=10, color=text)
        ax.set_facecolor(surface)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.xaxis.grid(True, color=grid, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=text2)
    axes[-1].set_xlim(0, span * 1.02)
    axes[-1].set_xlabel("time since first GPU operation of the call (ms)", color=text2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[c]) for c in color]
    fig.legend(handles, [label[c] for c in color], ncol=4, frameon=False, loc="lower center", fontsize=8,
               labelcolor=text)
    fig.patch.set_facecolor(surface)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_png, dpi=150)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == "plot":
        plot(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
