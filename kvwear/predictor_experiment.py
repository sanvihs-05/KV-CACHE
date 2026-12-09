"""Bayesian vs learned SSD admission vs the oracle: threshold sweeps on real and synthetic chats.

    python -m kvwear.predictor_experiment --trace ~/traces/wildchat_en.jsonl --out results/predictor

Uses the exact fast simulator (kvwear/fastsim.py: the real store and policy code, no files) on
OPT-1.3B's block geometry with the main campaign's tiers (256 MB RAM, 20 GB SSD) and OPT's real
tokenizer. For every slice (WildChat: disjoint 120-conversation slices, the predictors train on the
following conversations; synthetic: the default workload, different seeds), it runs:
  * fixed baselines: write_through, spill, no_ssd, oracle
  * reuse@t (Bayesian) and learned@t (logistic regression imitating the oracle), t = 0.1 .. 0.9
  * budget@r: learned scorer + endurance-budget controller, target admit rate r
Writes predictor.json (all runs + learned-model coefficients), predictor.md and pareto.png.
Metrics are codec-independent block counts; with int8 every byte count is x0.52.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BUDGETS = [0.2, 0.3, 0.4, 0.5]


def run_slice(name, wl, train, geom, ram_mb, ssd_gb, B):
    from .engines import KNOWN_SHAPES
    from .fastsim import simulate
    from .learned import train_learned
    from .policy import ContinuationModel
    from .workload import turn_gap_stats
    L, H, D = KNOWN_SHAPES[geom]
    bpt = L * 2 * H * D * 2
    kw = dict(block_tokens=B, bytes_per_token=bpt, shape_lhd=(L, H, D), ram_mb=ram_mb, ssd_gb=ssd_gb)
    counts, gaps = turn_gap_stats(train)
    model = train_learned(train, B, int(ram_mb * 2**20) // (bpt * B), ContinuationModel(counts, gaps))
    runs = []
    pols = ["write_through", "spill", "no_ssd", "oracle"] + [f"reuse@{t}/fp16" for t in THRESHOLDS] + \
           [f"learned@{t}/fp16" for t in THRESHOLDS] + [f"budget@{b}/fp16" for b in BUDGETS]
    for p in pols:
        r = simulate(wl, train, p, learned=model, **kw)
        runs.append({"slice": name, "policy": p, **{k: r[k] for k in (
            "app_ssd_writes", "app_bytes_written", "ssd_hits", "ram_hits", "misses", "recomputed_tokens",
            "cached_tokens", "prompt_tokens", "num_requests", "blocks_put")},
            **({"admit_rate": r.get("policy_admit_rate"), "final_threshold": r.get("policy_final_threshold")}
               if p.startswith("budget") else {}),
            **({"orphans_skipped": r.get("policy_orphans_skipped")} if p.startswith(("learned", "budget")) else {})})
    return runs, model


def summarize(runs):
    """Per slice: writes relative to write-through, SSD hits relative to the oracle (= hits that a
    perfect admission keeps), extra recomputed tokens relative to the oracle."""
    by = {}
    for r in runs:
        by.setdefault(r["slice"], {})[r["policy"]] = r
    rows = {}
    for sl, d in by.items():
        wt, orc = d["write_through"], d["oracle"]
        for p, r in d.items():
            x = rows.setdefault(p, {"writes": [], "hits": [], "recomp": []})
            x["writes"].append(r["app_ssd_writes"] / max(1, wt["app_ssd_writes"]))
            x["hits"].append(r["ssd_hits"] / max(1, orc["ssd_hits"]))
            x["recomp"].append(r["recomputed_tokens"] / max(1, orc["recomputed_tokens"]) - 1)
    out = {}
    for p, x in rows.items():
        out[p] = {k: statistics.fmean(v) for k, v in x.items()}
        out[p].update({f"{k}_sd": (statistics.stdev(v) if len(v) > 1 else 0.0) for k, v in x.items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default="~/traces/wildchat_en.jsonl")
    ap.add_argument("--out", default="results/predictor")
    ap.add_argument("--slices", type=int, default=10)
    ap.add_argument("--convs", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--model", default="facebook/opt-1.3b")
    ap.add_argument("--ram-mb", type=float, default=256)
    ap.add_argument("--ssd-gb", type=float, default=20)
    a = ap.parse_args(argv)
    from .config import load_config
    from .fastsim import workloads_like_runner
    from .learned import FEATURES
    from .workload import HFTokenizer
    tok = HFTokenizer(a.model)
    cfg = load_config("configs/default.yaml", [])
    B = cfg.store.block_tokens
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"setup": vars(a), "features": FEATURES, "workloads": {}}
    for kind in ("wildchat", "synthetic"):
        runs, models = [], []
        n = a.slices if kind == "wildchat" else a.seeds
        for i in range(n):
            w = cfg.workload
            if kind == "wildchat":
                w.source, w.trace_path, w.trace_skip, w.num_conversations = "trace", a.trace, i * 2 * a.convs, a.convs
            else:
                w.source, w.seed, w.num_conversations, w.trace_skip = "synthetic", i, 20, 0
            wl, train = workloads_like_runner(w, tok, 2048)
            r, m = run_slice(f"{kind}-{i}", wl, train, a.model, a.ram_mb, a.ssd_gb, B)
            runs += r
            models.append({"importance": m.importance(), "n_train": m.n_train, "pos_rate": m.pos_rate,
                           "train_acc": m.train_acc})
            s = {x["policy"]: x for x in r}
            print(f"{kind} {i}: requests {len(wl.requests)}  writes wt {s['write_through']['app_ssd_writes']} "
                  f"reuse {s['reuse@0.5/fp16']['app_ssd_writes']} learned {s['learned@0.5/fp16']['app_ssd_writes']} "
                  f"oracle {s['oracle']['app_ssd_writes']} | hits reuse {s['reuse@0.5/fp16']['ssd_hits']} "
                  f"learned {s['learned@0.5/fp16']['ssd_hits']} oracle {s['oracle']['ssd_hits']}", flush=True)
        imp = {f: statistics.fmean(m["importance"][f] for m in models) for f in FEATURES}
        res["workloads"][kind] = {"runs": runs, "summary": summarize(runs), "importance": imp,
                                  "train_examples": statistics.fmean(m["n_train"] for m in models),
                                  "train_pos_rate": statistics.fmean(m["pos_rate"] for m in models),
                                  "train_acc": statistics.fmean(m["train_acc"] for m in models)}
    (out / "predictor.json").write_text(json.dumps(res, indent=1))
    write_md(res, out)
    plot(res, out)


def hits_at(s: dict, pre: str, writes: float):
    """SSD hits kept at a given write fraction, interpolated linearly along the threshold curve."""
    pts = sorted((s[f"{pre}@{t}/fp16"]["writes"], s[f"{pre}@{t}/fp16"]["hits"]) for t in THRESHOLDS)
    for (w0, h0), (w1, h1) in zip(pts, pts[1:]):
        if w0 <= writes <= w1:
            return h0 + (h1 - h0) * (writes - w0) / (w1 - w0) if w1 > w0 else h0
    return None


def write_md(res, out):
    L = ["# SSD admission: Bayesian vs learned vs oracle\n",
         "Exact fast simulation (real store/policy code), OPT-1.3B geometry, 256 MB RAM / 20 GB SSD tiers, OPT tokenizer. "
         "writes = SSD block writes / write-through; hits = SSD hits / the oracle's (perfect admission); "
         "extra recompute = recomputed prompt tokens vs the oracle. Mean over slices.\n"]
    for kind, d in res["workloads"].items():
        s = d["summary"]
        L += [f"\n## {kind}\n", "| policy | writes vs write-through | SSD hits kept (vs oracle) | extra recompute |",
              "|---|---|---|---|"]
        order = ["write_through", "spill", "oracle", "reuse@0.5/fp16", "learned@0.5/fp16"] + \
                [f"budget@{b}/fp16" for b in BUDGETS] + ["no_ssd"]
        for p in order:
            if p in s:
                x = s[p]
                L.append(f"| {p} | {100 * x['writes']:.1f}% ± {100 * x['writes_sd']:.1f} | {100 * x['hits']:.1f}% ± "
                         f"{100 * x['hits_sd']:.1f} | {100 * x['recomp']:+.1f}% |")
        L += ["\nAt equal SSD writes (interpolated along each threshold curve): SSD hits kept\n",
              "| writes (% of write-through) | Bayesian | learned | difference |", "|---|---|---|---|"]
        for lvl in (0.3, 0.4, 0.5, 0.6, 0.7):
            hb, hl = hits_at(s, "reuse", lvl), hits_at(s, "learned", lvl)
            if hb is not None and hl is not None:
                L.append(f"| {100 * lvl:.0f}% | {100 * hb:.0f}% | {100 * hl:.0f}% | {100 * (hl - hb):+.0f} pts |")
        L += ["\nThreshold sweeps (writes / hits kept):\n", "| t | reuse (Bayes) | learned |", "|---|---|---|"]
        for t in THRESHOLDS:
            r, l = s[f"reuse@{t}/fp16"], s[f"learned@{t}/fp16"]
            L.append(f"| {t} | {100 * r['writes']:.0f}% / {100 * r['hits']:.0f}% | {100 * l['writes']:.0f}% / "
                     f"{100 * l['hits']:.0f}% |")
        L += ["\nLearned model: standardized coefficients (log-odds per +1 std), mean over slices; "
              f"{d['train_examples']:.0f} training evictions per slice, {100 * d['train_pos_rate']:.0f}% re-read, "
              f"training accuracy {100 * d['train_acc']:.0f}%.\n", "| feature | coefficient |", "|---|---|"]
        for f, c in sorted(d["importance"].items(), key=lambda kv: -abs(kv[1])):
            L.append(f"| {f} | {c:+.2f} |")
    (out / "predictor.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def plot(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res["workloads"]), figsize=(12, 4.6))
    for ax, (kind, d) in zip(axes, res["workloads"].items()):
        s = d["summary"]
        for pre, col, lab in (("reuse", "#2a78d6", "Bayesian (reuse@t)"), ("learned", "#1baf7a", "learned (learned@t)")):
            xs = [100 * s[f"{pre}@{t}/fp16"]["writes"] for t in THRESHOLDS]
            ys = [100 * s[f"{pre}@{t}/fp16"]["hits"] for t in THRESHOLDS]
            ax.plot(xs, ys, "o-", color=col, label=lab, ms=5)
            m = s[f"{pre}@0.5/fp16"]
            ax.scatter([100 * m["writes"]], [100 * m["hits"]], s=110, facecolor="none", edgecolor=col, lw=2)
        xb = [100 * s[f"budget@{b}/fp16"]["writes"] for b in BUDGETS]
        yb = [100 * s[f"budget@{b}/fp16"]["hits"] for b in BUDGETS]
        ax.plot(xb, yb, "s--", color="#eb6834", label="learned + budget controller", ms=5)
        o, w, sp = s["oracle"], s["write_through"], s["spill"]
        ax.scatter([100 * o["writes"]], [100 * o["hits"]], marker="*", s=220, color="#0b0b0b", label="oracle", zorder=5)
        ax.scatter([100 * sp["writes"]], [100 * sp["hits"]], marker="D", s=50, color="#898781", label="spill / write-through")
        ax.set_xlabel("SSD writes (% of write-through)")
        ax.set_ylabel("SSD hits kept (% of oracle)")
        ax.set_title(kind)
        ax.grid(alpha=.3)
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Admission trade-off: fewer writes (left) while keeping SSD hits (up)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=150)


def report_only(out="results/predictor"):
    """Rewrite predictor.md and pareto.png from predictor.json."""
    o = Path(out)
    res = json.loads((o / "predictor.json").read_text())
    write_md(res, o)
    plot(res, o)


if __name__ == "__main__":
    main()
