"""Compare the three end-to-end data paths (linux/gpu_loop_e2e.sh): cpu, cuda (fp16 attention), cuda-int8.

    python -m kvwear.cuda.compare_loop --runs results/cuda/loop/runs --out results/cuda/loop
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

MODES = ["cpu", "cuda", "cuda-int8"]


def mode_of(d: dict) -> str:
    if d.get("codec_device") != "cuda":
        return "cpu"
    return "cuda-int8" if d.get("gpu_kv") == "int8" else "cuda"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/cuda/loop/runs")
    ap.add_argument("--out", default="results/cuda/loop")
    a = ap.parse_args(argv)
    groups: dict = {}
    for p in sorted(Path(a.runs).glob("*/summary.json")):
        d = json.loads(p.read_text())
        groups.setdefault((d["config_name"], d["policy"]), {}).setdefault(mode_of(d), []).append(d)

    def m(rs, k):
        xs = [r[k] for r in rs if r.get(k) is not None]
        return statistics.fmean(xs) if xs else float("nan")

    def sd(rs, k):
        xs = [r[k] for r in rs if r.get(k) is not None]
        return statistics.stdev(xs) if len(xs) > 1 else 0.0

    lines = ["# End-to-end data paths: CPU codec vs CUDA codec (fp16 attention) vs closed int8 loop\n",
             "Same trace and policy; only the data path differs. TTFT and latency are means over all requests "
             "(± std over repetitions). load = cached KV onto the GPU; extract = new KV off the GPU; encode = "
             "quantization time in the SSD writer thread; PCIe = KV bytes moved host <-> GPU by the engine and "
             "the GPU codec (not counted on the cpu path).\n",
             "| config | policy | path | reps | TTFT (s) | mean latency (s) | decode tok/s | load (s) | "
             "extract (s) | writer encode (s) | PCIe GB | SSD GB written | SSD hits |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out_rows = []
    for (cfg, pol), by in sorted(groups.items()):
        for mode in MODES:
            rs = by.get(mode)
            if not rs:
                continue
            row = {"config": cfg, "policy": pol, "path": mode, "reps": len(rs),
                   "ttft_s": m(rs, "ttft_mean_s"), "ttft_sd": sd(rs, "ttft_mean_s"),
                   "latency_s": m(rs, "latency_mean_s"), "latency_sd": sd(rs, "latency_mean_s"),
                   "decode_tok_s": m(rs, "decode_tok_per_s"), "load_s": m(rs, "load_s_total"),
                   "extract_s": m(rs, "extract_s_total"), "encode_s": m(rs, "encode_s"),
                   "pcie_gb": m(rs, "pcie_bytes") / 1e9 if mode != "cpu" else float("nan"),
                   "ssd_gb": m(rs, "app_bytes_written") / 1e9, "ssd_hits": m(rs, "ssd_hits")}
            out_rows.append(row)
            pc = "–" if mode == "cpu" else f"{row['pcie_gb']:.2f}"
            lines.append(f"| {cfg} | {pol} | {mode} | {len(rs)} | {row['ttft_s']:.3f} ± {row['ttft_sd']:.3f} | "
                         f"{row['latency_s']:.3f} ± {row['latency_sd']:.3f} | {row['decode_tok_s']:.1f} | "
                         f"{row['load_s']:.1f} | {row['extract_s']:.1f} | {row['encode_s']:.1f} | {pc} | "
                         f"{row['ssd_gb']:.2f} | {row['ssd_hits']:.0f} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.json").write_text(json.dumps(out_rows, indent=1))
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
