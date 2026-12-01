"""Admission policies on REAL multi-turn chats (WildChat-1M) vs the synthetic workload.

    python -m kvwear.trace_experiment --trace ~/traces/wildchat_en.jsonl --out results/trace

Admission and write decisions depend only on the token trace (block hashes, turn structure,
the predictor), never on KV values, so this sweep uses the `sim` engine with the model's REAL
tokenizer: every write / hit / recompute count is what the hf engine would produce for the same
trace, at a fraction of the time. Timing columns from sim runs are modelled and are not reported.
To spare the laptop's SSD, the sweep runs on OPT-125m's block geometry (same tokenizer as
OPT-1.3B, 5.33x smaller blocks) with the RAM tier shrunk by the same factor, so it holds the same
number of blocks; byte counts are scaled back to OPT-1.3B. The offload dir defaults to /dev/shm.

For each of `--slices` disjoint slices of `--convs` conversations (the predictor trains on the
conversations that follow each slice), every policy runs on the identical trace.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import statistics
from pathlib import Path

from .engines import KNOWN_SHAPES
from .runner import main as run_main

POLICIES = ["no_ssd", "write_through", "spill", "reuse", "oracle", "spill_int8", "reuse_int8"]
KEYS = ["prompt_tokens", "cached_tokens", "recomputed_tokens", "ram_hits", "ssd_hits", "misses",
        "blocks_put", "ssd_admitted", "ssd_dropped", "app_ssd_writes", "app_bytes_written", "app_ssd_reads",
        "num_requests", "num_conversations"]


def one(policy: str, sets: list[str], tag: str, out: Path) -> dict:
    done = out / "runs" / f"{tag}-{policy}" / "summary.json"
    if done.exists():                                  # resume: keep finished runs
        return json.loads(done.read_text())
    buf = io.StringIO()
    args = ["--config", "configs/default.yaml", "--engine", "sim", "--policy", policy, "--quiet",
            "--run-id", f"{tag}-{policy}", "--set", f"results_dir={out}"]
    for s in sets:
        args += ["--set", s]
    with contextlib.redirect_stdout(buf):
        run_main(args)
    line = [l for l in buf.getvalue().splitlines() if l.startswith("KVWEAR_RESULT")][0]
    return json.loads(line.split(" ", 1)[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", default="~/traces/wildchat_en.jsonl")
    ap.add_argument("--out", default="results/trace")
    ap.add_argument("--convs", type=int, default=300)
    ap.add_argument("--slices", type=int, default=3)
    ap.add_argument("--ram-mb", type=float, default=256)
    ap.add_argument("--ssd-gb", type=float, default=20, help="SSD tier capacity for --model (scaled like RAM)")
    ap.add_argument("--model", default="facebook/opt-1.3b", help="model whose numbers are reported")
    ap.add_argument("--geometry", default="facebook/opt-125m",
                    help="model whose (smaller) blocks are actually written; same tokenizer as --model")
    ap.add_argument("--offload", default="/dev/shm/kvwear_trace")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    def bpt(m):
        L, H, D = KNOWN_SHAPES[m]
        return L * 2 * H * D * 2
    a.scale = bpt(a.model) / bpt(a.geometry)          # OPT-1.3B / OPT-125m = 5.33
    common = [f"engine.model={a.geometry}", "engine.sim_tokenizer=model", "engine.sim_prefill_s_per_token=0",
              "engine.sim_decode_s_per_token=0", f"store.ram_mb={a.ram_mb / a.scale}",
              f"store.ssd_gb={a.ssd_gb / a.scale}", f"store.offload_dir={a.offload}", "store.async_writes=false"]
    rows = []
    workloads = [(f"wildchat slice {i}", [f"workload.source=trace", f"workload.trace_path={a.trace}",
                                          f"workload.trace_skip={i * 2 * a.convs}",
                                          f"workload.num_conversations={a.convs}"]) for i in range(a.slices)]
    workloads += [(f"synthetic seed {i}", ["workload.source=synthetic", f"workload.seed={i}",
                                           "workload.num_conversations=20"]) for i in range(a.slices)]
    for wname, wsets in workloads:
        for pol in POLICIES:
            r = one(pol, common + wsets, f"{wname.replace(' ', '_')}", out)
            row = {"workload": wname, "policy": pol, **{k: r.get(k) for k in KEYS}}
            row["app_bytes_written"] = r["app_bytes_written"] * a.scale        # OPT-1.3B-equivalent bytes
            rows.append(row)
            print(f"{wname:18s} {pol:14s} writes {row['app_bytes_written'] / 2**30:7.3f} GiB  "
                  f"ssd hits {r['ssd_hits']:5d}  recomputed {r['recomputed_tokens']:7d}", flush=True)
    with open(out / "trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_report(rows, out, a)


def _agg(rows, kind, pol, key):
    xs = [r[key] for r in rows if r["workload"].startswith(kind) and r["policy"] == pol]
    return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def write_report(rows, out: Path, a):
    lines = [f"# Admission policies on real chats (WildChat-1M) vs the synthetic workload\n",
             f"{a.model}, {a.ram_mb:.0f} MB RAM tier (bytes are {a.model}-equivalent; runs used {a.geometry} "
             f"blocks with a RAM and SSD tiers of the same block capacity), sim engine with the real tokenizer "
             f"(write / hit / recompute counts are engine-independent). WildChat: {a.slices} disjoint slices of "
             f"{a.convs} English conversations; synthetic: {a.slices} seeds of the default workload. Mean ± std "
             f"over slices/seeds.\n"]
    for kind in ("wildchat", "synthetic"):
        sub = [r for r in rows if r["workload"].startswith(kind)]
        if not sub:
            continue
        wt, _ = _agg(rows, kind, "write_through", "app_bytes_written")
        n_req = statistics.fmean(r["num_requests"] for r in sub)
        n_conv = statistics.fmean(r["num_conversations"] for r in sub)
        lines += [f"\n## {kind} ({n_conv:.0f} conversations, {n_req:.0f} requests per run)\n",
                  "| policy | SSD writes (GiB) | vs write-through | SSD hits | recomputed tokens | blocks dropped |",
                  "|---|---|---|---|---|---|"]
        for pol in POLICIES:
            m, s = _agg(rows, kind, pol, "app_bytes_written")
            h, _ = _agg(rows, kind, pol, "ssd_hits")
            rc, _ = _agg(rows, kind, pol, "recomputed_tokens")
            dr, _ = _agg(rows, kind, pol, "ssd_dropped")
            red = f"{100 * (m / wt - 1):+.0f}%" if wt else "–"
            if pol == "write_through":
                red = "baseline"
            lines.append(f"| {pol} | {m / 2**30:.3f} ± {s / 2**30:.3f} | {red} | {h:.0f} | {rc:,.0f} | {dr:.0f} |")
    (out / "trace.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "trace.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
