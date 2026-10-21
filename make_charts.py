# make_charts.py
# ============================================================
# Report charts from the saved results (no simulation needed).
#
#   python make_charts.py
#
# Reads  results/test_results_v2.json   (written by evaluate.py)
#        results/neuroflow_v2_best_training_log.csv  (written by train.py)
# Writes results/chart_test_comparison.png
#        results/chart_rush_hour.png
#        results/chart_training_curve.png
# ============================================================

import os
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

ACCENT = "#2a78d6"     # NeuroFlow
GRAY = "#b4b2aa"       # baselines (context)
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def test_chart():
    path = os.path.join(RESULTS, "test_results_v2.json")
    if not os.path.exists(path):
        print("No test results yet (run: python train.py, then python evaluate.py); skipping test chart")
        return
    with open(path) as f:
        res = json.load(f)
    order = ["Fixed timer (42 s)", "Random (coin flip)", "Max-pressure (rule)",
             "Actuated (hand-tuned rule)", "NeuroFlow + ambulance priority"]
    labels = ["Fixed timer\n(normal lights)", "Random\n(coin flip)", "Max-pressure\n(rule)",
              "Actuated\n(hand-tuned)", "NeuroFlow\n(AI)"]
    names = [n for n in order if n in res]
    vals = [res[n]["all"]["avg_wait_s"] for n in names]
    base = res["Fixed timer (42 s)"]["all"]["avg_wait_s"]
    colors = [ACCENT if "NeuroFlow" in n else GRAY for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    bars = ax.bar(range(len(vals)), vals, color=colors, width=0.6, edgecolor=SURFACE, linewidth=2)
    for b, v, n in zip(bars, vals, names):
        txt = f"{v:.1f} s" if "Fixed" in n else f"{v:.1f} s\n({(base - v) / base * 100:.0f}% less)"
        ax.text(b.get_x() + b.get_width() / 2, v + base * 0.02, txt, ha="center", va="bottom",
                fontsize=10, color=INK, fontweight="bold" if "NeuroFlow" in n else "normal")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([labels[order.index(n)] for n in names], color=INK)
    ax.set_ylabel("Average waiting time per vehicle (s)", color=INK2)
    ax.set_ylim(0, base * 1.25)
    n_sc = len(res["NeuroFlow + ambulance priority"]["per_scenario_wait"])
    ax.set_title(f"Held-out test: {n_sc} unseen traffic scenarios (lower is better)",
                 color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    out = os.path.join(RESULTS, "chart_test_comparison.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("Saved", out)


def rush_hour_chart():
    path = os.path.join(RESULTS, "test_results_v2.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        res = json.load(f)
    if "_rush_hour" not in res:
        print("No rush-hour results (evaluate.py was run with --no-heavy); skipping rush-hour chart")
        return
    names = ["Fixed timer (42 s)", "Actuated (hand-tuned rule)", "NeuroFlow + ambulance priority"]
    labels = ["Fixed timer", "Actuated rule", "NeuroFlow (AI)"]
    colors = ["#d9d7cf", GRAY, ACCENT]
    groups = [("Normal\ntraffic", {n: res[n]["all"]["avg_wait_s"] for n in names})]
    for key, title in (("x2.0", "2x traffic"), ("x3.0", "3x traffic")):
        groups.append((title, {n: res["_rush_hour"][key][n]["avg_wait_s"] for n in names}))

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    width = 0.26
    top = max(v for _, g in groups for v in g.values())
    for gi, (title, vals) in enumerate(groups):
        base = vals[names[0]]
        for k, n in enumerate(names):
            x = gi + (k - 1) * width
            v = vals[n]
            ax.bar(x, v, width * 0.92, color=colors[k], label=labels[k] if gi == 0 else None)
            txt = f"{v:.1f}" if k == 0 else f"{v:.1f}\n-{(base - v) / base * 100:.0f}%"
            ax.text(x, v + top * 0.015, txt, ha="center", va="bottom", fontsize=8.5, color=INK,
                    fontweight="bold" if k == 2 else "normal")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], color=INK)
    ax.set_ylabel("Average waiting time per vehicle (s)", color=INK2)
    ax.set_ylim(0, top * 1.25)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Held-out test at normal and rush-hour traffic (lower is better)",
                 color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    out = os.path.join(RESULTS, "chart_rush_hour.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("Saved", out)


def training_chart():
    path = os.path.join(RESULTS, "neuroflow_v2_best_training_log.csv")
    if not os.path.exists(path):
        print("No training log found, skipping training chart")
        return
    eps, imp = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["val_improvement_pct"]:
                eps.append(int(row["episode"]))
                imp.append(float(row["val_improvement_pct"]))
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.plot(eps, imp, color=ACCENT, linewidth=2, marker="o", markersize=4)
    ax.axhline(30, color=INK2, linewidth=1, linestyle="--")
    ax.text(eps[0], 31, "30% target", color=INK2, fontsize=9, va="bottom")
    best = max(range(len(imp)), key=lambda i: imp[i])
    ax.annotate(f"best: {imp[best]:.0f}% (saved)", (eps[best], imp[best]),
                xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xlabel("Training episode", color=INK2)
    ax.set_ylabel("Less waiting than fixed timer (%)", color=INK2)
    ax.set_ylim(0, 100)
    ax.set_title("Validation score during training (separate scenarios from the test set)",
                 color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    out = os.path.join(RESULTS, "chart_training_curve.png")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    test_chart()
    rush_hour_chart()
    training_chart()
