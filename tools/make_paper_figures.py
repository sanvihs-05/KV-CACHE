"""Paper figures that are not produced by the experiment scripts themselves.

Reads the recorded results (results/final, results/trace, results/predictor) and writes PNGs to
docs/figures/. Colours match the experiment reports: grey = baseline, green = quantize only,
blue = reuse-aware, orange = oracle.

    python tools/make_paper_figures.py [--trace ~/traces/wildchat_en.jsonl]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

GREY, GREEN, BLUE, ORANGE, PURPLE = "#8a8984", "#1baf7a", "#2a78d6", "#eb6834", "#7b5ea7"
INK, MUTED, GRID = "#222222", "#555555", "#e3e3e3"

SETTINGS = [  # label, report dir (Linux block-device counter, 3 repetitions)
    ("OPT-1.3B\n2K context", "report_ram256_linux"),
    ("OPT-1.3B\n1K context", "report_ram256_ctx1000_linux"),
    ("Qwen2.5-0.5B\nshort chats", "report_qwen_linux_bytes_written"),
    ("Qwen2.5-0.5B\n8-12K docs", "report_qwen_long_linux_bytes_written"),
]


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, text, sub=None):
    ax.set_title(text, loc="left", fontsize=12, color=INK, pad=22 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def read_summary(rep):
    rows = csv.DictReader(open(ROOT / "results" / "final" / rep / "summary.csv", encoding="utf-8"))
    return {r["policy"]: r for r in rows}


def wildchat_saved():
    rows = [r for r in csv.DictReader(open(ROOT / "results" / "trace" / "trace.csv", encoding="utf-8"))
            if r["workload"].startswith("wildchat")]
    by: dict = {}
    for r in rows:
        by.setdefault(r["policy"], []).append(float(r["app_bytes_written"]))
    base = statistics.fmean(by["write_through"])
    return {p: 100 * (1 - statistics.fmean(v) / base) for p, v in by.items()}


# --------------------------------------------------------------------------- figure 1: architecture

def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, head, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color + "18", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h - 3.2, head, ha="center", va="center", fontsize=10.5, color=INK,
                weight="bold")
        ax.text(x + w / 2, y + h / 2 - 2.5, body, ha="center", va="center", fontsize=8.3, color=MUTED,
                linespacing=1.35)

    def arrow(x0, y0, x1, y1, text=None, color=INK, dy=1.6, rad=0.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                     color=color, lw=1.4, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=8,
                    color=color)

    box(1, 6, 17, 20, "GPU", "model runs prefill\n+ decode attention\n(fp16 or int8 KV)", GREY)
    box(27, 6, 18, 20, "RAM tier", "LRU by bytes\nblocks of 64 tokens\nkeyed by prefix hash", BLUE)
    box(78, 6, 20, 20, "SSD tier", "one file per block\nasync writer\nLRU by capacity", ORANGE)

    # admission gate
    gx, gy = 61, 20
    ax.add_patch(plt.Polygon([[gx - 6, gy], [gx, gy + 6.5], [gx + 6, gy], [gx, gy - 6.5]],
                             fc=GREEN + "22", ec=GREEN, lw=1.6))
    ax.text(gx, gy + 0.8, "admit?", ha="center", va="center", fontsize=10, weight="bold", color=INK)
    ax.text(gx, gy - 2.4, "policy", ha="center", va="center", fontsize=8, color=MUTED)

    arrow(19.2, 20, 26.0, 20, "new blocks", dy=1.0)
    arrow(26.0, 12, 19.2, 12, "hits", dy=1.0)
    arrow(45.8, 20, 54.6, 20, "evicted")
    arrow(67.4, 20, 77.2, 20, "write + codec", color=ORANGE)
    arrow(77.2, 9, 45.8, 9, None, color=BLUE)
    ax.text(61.5, 6.2, "SSD hit: read, decode, promote to RAM", ha="center", fontsize=8, color=BLUE)
    arrow(gx, gy + 6.9, gx, 31.5, None, color=MUTED)
    ax.text(gx, 32.3, "drop: never written (a later miss recomputes the prefix)", ha="center", fontsize=8,
            color=MUTED)

    ax.text(1, 0.6, "Write-through baseline: every new block goes to the SSD.  kvwear: only blocks the "
                    "admission policy expects to be read again, optionally quantized to int8/int4.",
            fontsize=8.6, color=INK)
    save(fig, "fig1_architecture.png")


# --------------------------------------------------------------------------- figure: savings by setting

def fig_savings_settings():
    labels, data = [], {p: [] for p in ("reuse", "spill_int8", "reuse_int8", "oracle")}
    for label, rep in SETTINGS:
        s = read_summary(rep)
        labels.append(label)
        for p in data:
            data[p].append(float(s[p]["writes_saved_pct"]) if p in s else float("nan"))
    w = wildchat_saved()
    labels.append("Real ChatGPT chats\n(WildChat, OPT-1.3B)")
    for p in data:
        data[p].append(w.get(p, float("nan")))

    fig, ax = plt.subplots(figsize=(10, 4.2))
    series = [("reuse", "reuse-aware admission (fp16)", BLUE + "99"),
              ("spill_int8", "int8 only (spill_int8)", GREEN),
              ("reuse_int8", "reuse-aware + int8", BLUE)]
    bw = 0.25
    for i, (p, name, c) in enumerate(series):
        xs = [k + (i - 1) * bw for k in range(len(labels))]
        bars = ax.bar(xs, data[p], bw * 0.92, color=c, label=name)
        for x, v in zip(xs, data[p]):
            if v == v:
                ax.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=8,
                        color=INK if p == "reuse_int8" else MUTED,
                        weight="bold" if p == "reuse_int8" else None)
        del bars
    for k, v in enumerate(data["oracle"]):
        if v == v:
            ax.plot([k - 1.5 * bw, k - 0.5 * bw], [v, v], color=ORANGE, lw=2.2,
                    label="oracle admission bound (fp16)" if k == 0 else None)
    ax.set_xticks(range(len(labels)), labels, fontsize=8.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("SSD writes saved vs write-through (%)", fontsize=9.5, color=INK)
    ax.axvline(len(labels) - 1.5, color="#bbbbbb", lw=0.8, ls=":")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0))
    title(ax, "Admission and int8 compound in every setting",
          "measured settings: Linux block-device counter, 3 repetitions; WildChat: exact write counts, "
          "3 slices x 120 conversations")
    ax.set_ylim(0, 108)
    save(fig, "fig_savings_by_setting.png")


# --------------------------------------------------------------------------- figure: drive lifetime

def fig_lifetime(tbw=300.0, amp=2.0, chats=300):
    s = read_summary("report_ram256_linux")
    pols = [("write_through", "write-through", GREY), ("spill", "spill (write-back)", GREY),
            ("reuse", "reuse-aware", BLUE + "99"), ("oracle", "oracle admission", ORANGE),
            ("spill_int8", "int8 only", GREEN), ("reuse_int8", "reuse-aware + int8", BLUE),
            ("reuse_int4", "reuse-aware + int4", BLUE)]
    pols = [p for p in pols if p[0] in s]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ys = list(range(len(pols)))[::-1]
    for y, (p, name, c) in zip(ys, pols):
        g = float(s[p]["gb_per_chat"])
        yrs = tbw * 1000 / (g * chats * 365)
        ax.barh(y + 0.18, yrs, 0.34, color=c)
        ax.barh(y - 0.18, yrs / amp, 0.34, color=c, alpha=0.45, hatch="///", edgecolor="white", lw=0)
        ax.text(yrs + 2, y + 0.18, f"{yrs:.{1 if yrs < 100 else 0}f} y  ({100 * g * chats * 365 / 1000 / tbw:.1f}% of TBW/yr)",
                va="center", fontsize=8, color=INK)
        ax.text(yrs / amp + 2, y - 0.18, f"{yrs / amp:.0f} y", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(ys, [n for _, n, _ in pols], fontsize=9)
    ax.axvline(5, color=ORANGE, lw=1, ls=":")
    ax.text(6, len(pols) - 0.45, "5-year warranty", fontsize=8, color=ORANGE)
    ax.set_xlabel(f"years until the {tbw:.0f} TBW rating from KV writes alone", fontsize=9.5)
    ax.set_xlim(0, max(tbw * 1000 / (float(s[p]["gb_per_chat"]) * chats * 365) for p, _, _ in pols) * 1.35)
    style(ax, "x")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="KV bytes as written by the VM (Linux counter)"),
                       Patch(facecolor=GREY, alpha=0.45, hatch="///", edgecolor="white",
                             label=f"incl. {amp:.1f}x measured WSL2 amplification (SMART)")],
              frameon=False, fontsize=8, loc="upper right")
    title(ax, f"Projected SSD lifetime at {chats} chats/day (OPT-1.3B, 256 MB RAM tier)",
          f"from measured GB per chat; 512 GB drive rated {tbw:.0f} TBW; lifetime scales as 1 / chats per day")
    save(fig, "fig_lifetime.png")


# --------------------------------------------------------------------------- predictor figures

def _pred():
    return json.loads((ROOT / "results" / "predictor" / "predictor.json").read_text())


NICE = {"p_bayes": "Bayesian P(return)", "log_turn": "turn index (log)", "has_doc": "pasted document",
        "log_idle": "idle time (log)", "shared": "shared by >= 2 chats", "live": "still in a live context",
        "rel_pos": "position in prompt", "log_blocks": "prompt length (log)", "log_age": "block age (log)",
        "log_uses": "past requests for block (log)"}


def fig_importance():
    d = _pred()["workloads"]["wildchat"]
    imp = sorted(d["importance"].items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ys = range(len(imp))
    ax.barh(list(ys), [v for _, v in imp], color=[BLUE if v > 0 else ORANGE for _, v in imp], height=0.62)
    for y, (_, v) in zip(ys, imp):
        ax.text(v + (0.03 if v >= 0 else -0.03), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=INK)
    ax.set_yticks(list(ys), [NICE.get(k, k) for k, _ in imp], fontsize=8.8)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("standardized weight (log-odds per +1 std)", fontsize=9)
    ax.set_xlim(-1.3, 1.9)
    style(ax, "x")
    title(ax, "What the learned admission model relies on (WildChat)",
          f"logistic regression, {d['train_examples']:,.0f} training evictions per slice, "
          f"{100 * d['train_pos_rate']:.0f}% reused later; blue = favours writing")
    save(fig, "fig_learned_weights.png")


def fig_budget():
    runs = _pred()["workloads"]["wildchat"]["runs"]
    by: dict = {}
    for r in runs:
        by.setdefault(r["slice"], {})[r["policy"]] = r
    pols = [("reuse@0.5/fp16", "Bayesian\nthreshold 0.5", BLUE + "99"),
            ("learned@0.5/fp16", "learned\nthreshold 0.5", PURPLE),
            ("budget@0.4/fp16", "learned +\nbudget 40%", GREEN),
            ("budget@0.5/fp16", "learned +\nbudget 50%", GREEN)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, ylab in ((axes[0], "app_bytes_written", "SSD writes (% of write-through)"),
                          (axes[1], "ssd_hits", "SSD reloads kept (% of oracle)")):
        for i, (p, _, c) in enumerate(pols):
            vals = []
            for sl in by.values():
                ref = sl["write_through" if key == "app_bytes_written" else "oracle"][key]
                if p in sl and ref:
                    vals.append(100 * sl[p][key] / ref)
            xs = [i + (j - len(vals) / 2) * 0.03 for j in range(len(vals))]
            ax.scatter(xs, vals, s=16, color=c, alpha=0.75, edgecolor="none")
            m, sd = statistics.fmean(vals), statistics.stdev(vals)
            ax.plot([i - 0.25, i + 0.25], [m, m], color=INK, lw=1.6)
            ax.text(i + 0.28, m, f"{m:.0f}\n±{sd:.1f}", va="center", fontsize=7.8, color=INK)
        ax.set_xticks(range(len(pols)), [n for _, n, _ in pols], fontsize=8.3)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_xlim(-0.5, len(pols) - 0.2)
        style(ax)
    axes[0].set_title("Write volume per slice", loc="left", fontsize=11, color=INK)
    axes[1].set_title("Reloads kept per slice", loc="left", fontsize=11, color=INK)
    fig.suptitle("The budget controller makes write volume predictable (10 WildChat slices; "
                 "dots = slices, bar = mean, ± = std across slices)", x=0.01, ha="left", fontsize=9.5,
                 color=MUTED, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_budget.png")


# --------------------------------------------------------------------------- workload: WildChat

def fig_wildchat(trace: Path, sim_tokens_per_word=1.3):
    turns, user_words = [], []
    with open(trace, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            turns.append(len(row["turns"]))
            for t in row["turns"]:
                user_words.append(len(t.get("user", "").split()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    ax = axes[0]
    cap = 10
    counts = [sum(1 for t in turns if (t == k if k < cap else t >= cap)) for k in range(1, cap + 1)]
    pct = [100 * c / len(turns) for c in counts]
    ax.bar(range(1, cap + 1), pct, color=[ORANGE] + [BLUE] * (cap - 1), width=0.75)
    for k, v in zip(range(1, cap + 1), pct):
        ax.text(k, v + 0.8, f"{v:.0f}%", ha="center", fontsize=7.8, color=INK)
    ax.set_xticks(range(1, cap + 1), [str(k) for k in range(1, cap)] + [f"{cap}+"])
    ax.set_xlabel("turns per conversation", fontsize=9)
    ax.set_ylabel("% of conversations", fontsize=9)
    style(ax)
    ax.set_title(f"{len(turns):,} conversations, mean {statistics.fmean(turns):.1f} turns",
                 loc="left", fontsize=10.5, color=INK)
    ax = axes[1]
    edges = [0, 10, 25, 50, 100, 250, 500, 1000, 10 ** 9]
    names = ["<10", "10-25", "25-50", "50-100", "100-250", "250-500", "500-1K", ">1K"]
    h = [sum(1 for w in user_words if lo <= w < hi) for lo, hi in zip(edges, edges[1:])]
    ax.bar(range(len(h)), [100 * x / len(user_words) for x in h], color=BLUE, width=0.75)
    ax.set_xticks(range(len(h)), names, fontsize=8, rotation=30)
    ax.set_xlabel("words in a user message", fontsize=9)
    ax.set_ylabel("% of user messages", fontsize=9)
    style(ax)
    ax.set_title(f"median {statistics.median(user_words):.0f} words per message", loc="left",
                 fontsize=10.5, color=INK)
    fig.suptitle("WildChat-1M sample: orange = single-turn chats, whose KV no later turn reads",
                 x=0.01, ha="left", fontsize=9.5, color=MUTED, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_wildchat.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, default=Path.home() / "traces" / "wildchat_en.jsonl")
    a = ap.parse_args()
    fig_architecture()
    fig_savings_settings()
    fig_lifetime()
    fig_importance()
    fig_budget()
    if a.trace.exists():
        fig_wildchat(a.trace)
    else:
        print("trace not found, skipping fig_wildchat:", a.trace)


if __name__ == "__main__":
    main()
