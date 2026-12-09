"""GPU jobs for the live dashboard. Each job is a generator of JSON-able events; the server
streams them to the browser as they are produced, so results appear one kernel at a time."""
from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_state: dict = {}            # long-lived objects: model, tokenizer, cached inputs


def _torch():
    import torch
    return torch


def _warm(seconds: float = 0.8, settle: bool = True):
    """Sustained compute + memory load so the GPU leaves its idle P-state before anything is timed
    (a laptop GPU idles at ~200 MHz and needs a moment to reach full SM and memory clocks)."""
    torch = _torch()
    from ..cuda import ext
    e = ext()
    sms = dict(e.device_props(0))["sms"]
    if "warm_buf" not in _state:
        _state["warm_buf"] = (torch.empty(64 << 20, dtype=torch.uint8, device="cuda"),
                              torch.empty(64 << 20, dtype=torch.uint8, device="cuda"))
    a, b = _state["warm_buf"]

    def burst():
        e.peak_fp32(sms * 24, 2048)
        e.stream_bench(1, a, b, sms * 16)

    t0 = time.time()
    while time.time() - t0 < seconds:
        burst()
        torch.cuda.synchronize()
    if not settle:
        return
    # then keep the load on until the copy bandwidth stops rising (memory clock fully up), max ~4 s
    from ..cuda.bench import cuda_time
    best, flat = 0.0, 0
    t1 = time.time()
    while time.time() - t1 < 4.0 and flat < 3:
        burst()
        bw = 2 * a.numel() / cuda_time(lambda: e.stream_bench(1, a, b, sms * 16), 5, 1)
        flat = flat + 1 if bw < best * 1.02 else 0
        best = max(best, bw)


def _cuda_time(fn, iters: int, warmup: int = 3) -> float:
    """Best of two median-of-`iters` measurements, preceded by a short load burst so the clocks
    have not dropped while the CPU was busy (byte checks, Python) between measurements."""
    from ..cuda.bench import cuda_time
    _warm(0.12, settle=False)
    return min(cuda_time(fn, iters, warmup) for _ in range(2))


# --------------------------------------------------------------------------- device info + telemetry

def device_info() -> dict:
    torch = _torch()
    from ..cuda import ext
    e = ext()
    p = dict(e.device_props(0))
    mem = dict(e.device_memory_info(0))
    props = torch.cuda.get_device_properties(0)
    return {"name": torch.cuda.get_device_name(0), "sms": p["sms"], "cc": f"{p['cc_major']}.{p['cc_minor']}",
            "vram_gb": props.total_memory / 2**30, "peak_gbps": mem["peak_gbps"],
            "fp32_tflops_base": p["sms"] * 128 * 2 * p["clock_khz"] / 1e9, "l2_mb": p["l2_bytes"] / 2**20,
            "props": p}


_tele_lock = threading.Lock()
_battery = {"t": 0.0, "status": None}


def _battery_status():
    """Windows battery state seen from WSL (cached; powershell is slow). None = unknown / desktop."""
    if time.time() - _battery["t"] < 20:
        return _battery["status"]
    _battery["t"] = time.time()
    ps = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        out = subprocess.run([ps, "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"],
                             capture_output=True, text=True, timeout=8).stdout.strip()
        _battery["status"] = {"1": "battery", "2": "ac"}.get(out.splitlines()[0] if out else "", "ac" if out else None)
    except Exception:
        _battery["status"] = None
    return _battery["status"]


def telemetry() -> dict:
    q = ("clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,memory.total,pstate,"
         "clocks.max.sm")
    rec = {"t": time.time()}
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=4).stdout.strip().splitlines()[0]
        keys = ["sm_mhz", "mem_mhz", "power_w", "temp_c", "util_pct", "mem_used_mb", "mem_total_mb", "pstate",
                "sm_max_mhz"]
        for k, v in zip(keys, [x.strip() for x in out.split(",")]):
            try:
                rec[k] = float(v)
            except ValueError:
                rec[k] = v if k == "pstate" else None
    except Exception as ex:   # pragma: no cover - depends on the machine
        rec["error"] = str(ex)
    if _tele_lock.acquire(blocking=False):
        try:
            rec["power_source"] = _battery_status()
        finally:
            _tele_lock.release()
    else:
        rec["power_source"] = _battery["status"]
    return rec


# --------------------------------------------------------------------------- 1. quantize ladder

STAGES = ["v0 naive: thread per group", "v1 warp per group + shuffles", "v2 half2 vector I/O",
          "v3 register cache, one pass", "v4 sub-warp, 128-bit I/O"]


def job_quant(p: dict):
    torch = _torch()
    from ..codecs import Codec, EncodedBlock
    from ..cuda import ext
    e = ext()
    method = p.get("method", "int8")
    size = int(p.get("size", 48))                           # MiB of fp16 KV: 12 MiB = one OPT-1.3B block
    toks = max(64, size // 12 * 64)
    shape = (24, 2, 32, toks, 64)
    g = 64
    torch.manual_seed(0)
    x = (torch.randn(int(np.prod(shape)), device="cuda", dtype=torch.float32) * 1.5).half()
    n, G = x.numel(), x.numel() // g
    nbytes = 2 * n + (n + 2 * G if method == "int8" else n // 2 + 4 * G)
    flops = (3 if method == "int8" else 4) * n
    yield {"type": "meta", "method": method, "mib": n * 2 / 2**20, "bytes": nbytes, "flops": flops,
           "shape": list(shape)}
    yield {"type": "status", "text": "CPU reference encode (for the byte-identity check)..."}
    _warm(0.3, settle=False)
    arr = x.view(shape).cpu().numpy()
    cpu = np.frombuffer(memoryview(EncodedBlock(bytearray(Codec(method).encode(arr))).payload).cast("B"),
                        dtype=np.uint8)
    q = e.quant_int8 if method == "int8" else e.quant_int4
    iters = 8 if size >= 96 else 20
    yield {"type": "status", "text": "warming the GPU up to full clocks..."}
    _warm()
    for v, name in enumerate(STAGES):
        yield {"type": "status", "text": f"timing {name}..."}
        t = _cuda_time(lambda: q(x, g, v), iters)
        same = bool(np.array_equal(q(x, g, v).cpu().numpy(), cpu))
        yield {"type": "row", "key": f"v{v}", "name": name, "stage": v, "us": t * 1e6, "gbps": nbytes / t / 1e9,
               "gflops": flops / t / 1e9, "ai": flops / nbytes, "identical": same, "kind": "kvwear"}
    xs = x.view(-1, g)

    def torch_ops():
        if method == "int8":
            s = (xs.abs().amax(1, keepdim=True).float() / 127).clamp_min(1e-30)
            return torch.round(xs.float() / s).clamp(-127, 127).to(torch.int8)
        mn, mx = xs.amin(1, keepdim=True).float(), xs.amax(1, keepdim=True).float()
        s = ((mx - mn) / 15).clamp_min(1e-30)
        return torch.round((xs.float() - mn) / s).clamp(0, 15).to(torch.uint8)
    t = _cuda_time(torch_ops, iters)
    yield {"type": "row", "key": "torch", "name": "same math as PyTorch GPU ops", "stage": -1, "us": t * 1e6,
           "gbps": nbytes / t / 1e9, "gflops": flops / t / 1e9, "ai": flops / nbytes, "identical": None,
           "kind": "baseline"}
    del x
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 2. decode attention

MODELS = {"qwen": ("Qwen2.5-0.5B", 14, 2, 64), "llama": ("Llama-3-8B shape", 32, 8, 128),
          "opt": ("OPT-1.3B", 32, 32, 64)}


def job_attention(p: dict):
    torch = _torch()
    import torch.nn.functional as F
    from ..codecs import Codec
    from ..cuda import ext
    from ..cuda.attention import PagedInt8KV, dense_fp16_decode, reference
    mkey = p.get("model", "qwen")
    mname, hq, hkv, d = MODELS[mkey]
    T = int(p.get("tokens", 16384))
    T = max(64, T // 64 * 64)
    yield {"type": "status", "text": f"building {T} tokens of int8 KV blocks on the GPU..."}
    torch.manual_seed(1)
    kv = torch.randn(1, 2, hkv, T, d, device="cuda").half()
    codec = Codec("int8", device="cuda")
    kvh = kv.cpu().numpy()
    paged = PagedInt8KV.from_payloads([codec.encode(np.ascontiguousarray(kvh[:, :, :, t:t + 64]))
                                       for t in range(0, T, 64)])
    K, V = kv[0, 0].contiguous(), kv[0, 1].contiguous()
    q = torch.randn(hq, d, device="cuda").half()
    ref = reference(q, K, V)
    flops = hq * T * (4 * d + 4)
    int8_bytes, fp16_bytes = paged.nbytes, 2 * K.numel() * 2
    yield {"type": "meta", "model": mname, "hq": hq, "hkv": hkv, "d": d, "tokens": T, "flops": flops,
           "int8_mb": int8_bytes / 2**20, "fp16_mb": fp16_bytes / 2**20, "gqa": hq // hkv}
    qs, Ks, Vs = q.view(1, hq, 1, d), K.unsqueeze(0), V.unsqueeze(0)
    if hq != hkv:
        Ks, Vs = Ks.repeat_interleave(hq // hkv, 1), Vs.repeat_interleave(hq // hkv, 1)
    full = torch.empty((2 * hkv, T, d), dtype=torch.float16, device="cuda")
    toffs = torch.arange(0, T, 64, dtype=torch.int32, device="cuda")
    meth = torch.ones(paged.offs.numel(), dtype=torch.int32, device="cuda")

    def unfused():
        ext().dequant_scatter(paged.base, paged.offs, toffs, meth, full, 64, paged.g)
        k2, v2 = full[:hkv].unsqueeze(0), full[hkv:].unsqueeze(0)
        if hkv != hq:
            k2, v2 = k2.repeat_interleave(hq // hkv, 1), v2.repeat_interleave(hq // hkv, 1)
        return F.scaled_dot_product_attention(qs, k2, v2)

    impls = [("sdpa", "PyTorch SDPA (fp16)", "baseline", lambda: F.scaled_dot_product_attention(qs, Ks, Vs),
              2 * Ks.numel() * 2),
             ("unfused", "dequantize, then SDPA", "baseline", unfused, int8_bytes),
             ("fp16", "kvwear split-K kernel, fp16 KV", "baseline", lambda: dense_fp16_decode(q, K, V), fp16_bytes)]
    names = {1: "v1 warp per token", 2: "v2 sub-warp per token, 8-byte loads", 3: "v3 GQA head packing",
             4: "v4 tensor cores (WMMA, smem tiles)", 5: "v5 tensor cores (mma.sync, registers)"}
    for v in ((1, 2, 3, 4, 5) if hq > hkv else (1, 2)):
        impls.append((f"v{v}", names[v], "kvwear", (lambda v=v: paged.decode(q, 0, variant=v)), int8_bytes))
    yield {"type": "status", "text": "warming the GPU up to full clocks..."}
    _warm()
    for key, name, kind, fn, nb in impls:
        yield {"type": "status", "text": f"timing {name}..."}
        t = _cuda_time(fn, 20)
        o = fn().reshape(hq, d).float()
        err = ((o - ref).norm() / ref.norm()).item()
        yield {"type": "row", "key": key, "name": name, "kind": kind, "us": t * 1e6, "gbps": nb / t / 1e9,
               "gflops": flops / t / 1e9, "ai": flops / int8_bytes if kind == "kvwear" or key == "unfused"
               else flops / nb, "err": err, "stage": int(key[1]) if key.startswith("v") else -1}
    del kv, K, V, Ks, Vs, paged, full
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- 3. roofline ceilings

def job_ceilings(p: dict):
    from ..cuda.roofline import measure_ceilings
    yield {"type": "status", "text": "warming the GPU up to full clocks..."}
    _warm(1.5)
    measure_ceilings(3)
    yield {"type": "status", "text": "FMA-chain and 128-bit streaming kernels..."}
    c = measure_ceilings(10)
    _state["ceilings"] = c
    yield {"type": "ceilings", "fp32_gflops": c["fp32_gflops_measured"], "read_gbps": c["dram_gbps_measured"]["read"],
           "copy_gbps": c["dram_gbps_measured"]["copy"], "write_gbps": c["dram_gbps_measured"]["write"],
           "spec_gbps": c["dram_gbps_spec"], "spec_gflops": c["fp32_gflops_spec_base_clock"]}


# --------------------------------------------------------------------------- 4. stream overlap

def job_overlap(p: dict):
    from ..cuda import bench_overlap as bo
    block = _state.get("overlap_block")
    if block is None:
        block = _state["overlap_block"] = np.random.default_rng(0).standard_normal(
            (24, 2, 32, 64, 64), dtype=np.float32).astype(np.float16)
    steps = int(p.get("steps", 6))
    yield {"type": "status", "text": "warm-up..."}
    _warm()
    bo.run("serial", 2, 1, block, None)
    bo.run("gpu-stream", 2, 1, block, None)
    base = min(bo.run("none", steps, 0, block, None)[0] for _ in range(2))
    yield {"type": "base", "model_s": base}
    for sch in ("serial", "cpu-thread", "gpu-stream"):
        yield {"type": "status", "text": f"running '{sch}'..."}
        tl = bo.Timeline()
        m, t = bo.run(sch, steps, 2, block, tl)
        spans = [{"lane": lane, "label": lab, "a": a, "b": b} for lane, lab, a, b in tl.resolve()]
        yield {"type": "schedule", "name": sch, "model_s": m, "total_s": t, "spans": spans,
               "model_slowdown_pct": 100 * (m / base - 1), "total_overhead_pct": 100 * (t / base - 1)}


# --------------------------------------------------------------------------- 5. occupancy (not streamed)

def occupancy() -> list[dict]:
    from ..cuda import ext
    from ..cuda.roofline import occupancy_rows
    return occupancy_rows(dict(ext().device_props(0)))


# --------------------------------------------------------------------------- 6. generation race

def _model():
    torch = _torch()
    if "model" not in _state:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = "Qwen/Qwen2.5-0.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16,
                                                     attn_implementation="sdpa").cuda().eval()
        from ..cuda.bench_generate import corpus_ids
        _state.update(model=model, tok=tok, corpus=corpus_ids(tok, 40000))
    return _state["model"], _state["tok"], _state["corpus"]


def job_generate(p: dict):
    torch = _torch()
    from transformers import DynamicCache
    from ..cuda.int8_cache import Int8GpuCache, use_int8_attention
    ctx = int(p.get("context", 16384))
    new = max(4, min(256, int(p.get("new", 64))))
    question = (p.get("question") or "What problem does this project study, and what are its main results?")[:400]
    penalty = 1.15                      # mild repetition penalty on generated tokens, identical for both sides
    yield {"type": "status", "text": "loading Qwen2.5-0.5B-Instruct (first run only)..."}
    model, tok, corpus = _model()

    def content(doc):
        return (f"Read the document and answer the question in a few sentences.\nQuestion: {question}\n\n"
                f"<document>\n{doc}\n</document>\n\nQuestion: {question}")
    overhead = len(tok.apply_chat_template([{"role": "user", "content": content("")}], add_generation_prompt=True)) + 8
    doc = tok.decode(corpus[:max(16, ctx - overhead)])
    ids = tok.apply_chat_template([{"role": "user", "content": content(doc)}],
                                  add_generation_prompt=True, return_tensors="pt").cuda()
    L = ids.shape[1]
    yield {"type": "meta", "context": L, "new": new, "question": question}
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    def pick(logits, seen):
        lg = logits[:, -1].float()
        if seen:
            idx = torch.tensor(sorted(seen), device=lg.device)
            v = lg[0, idx]
            lg[0, idx] = torch.where(v > 0, v / penalty, v * penalty)
        return lg.argmax(-1, keepdim=True)

    _warm(0.5)
    with torch.inference_mode():
        res = {}
        for side in ("fp16", "int8"):
            yield {"type": "status", "text": f"prefill {L} tokens into the {side} cache..."}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if side == "fp16":
                cache = DynamicCache()
            else:
                cache = Int8GpuCache.for_model(model, max_tokens=L + new + 8)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            nxt = pick(out.logits, set())
            torch.cuda.synchronize()
            res[side] = {"cache": cache, "nxt": nxt, "toks": [nxt.item()], "times": [], "done": False}
            del out
            yield {"type": "prefill", "side": side, "seconds": time.perf_counter() - t0}
        f, q = res["fp16"], res["int8"]
        kv_fp16 = sum(k.numel() * k.element_size() * 2 for k in f["cache"].key_cache)
        yield {"type": "kv", "fp16_mb": kv_fp16 / 2**20, "int8_mb": q["cache"].used_bytes() / 2**20}
        for side, r in res.items():
            yield {"type": "token", "side": side, "step": 0, "text": tok.decode(r["toks"]), "ms": None}
        for step in range(1, new):
            for side, r in res.items():
                if r["done"]:
                    continue
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if side == "fp16":
                    out = model(input_ids=r["nxt"], past_key_values=r["cache"], use_cache=True)
                else:
                    with use_int8_attention(model, r["cache"]):
                        out = model(input_ids=r["nxt"], past_key_values=r["cache"], use_cache=True)
                r["nxt"] = pick(out.logits, set(r["toks"]))
                tid = r["nxt"].item()                       # syncs: honest per-token latency
                dt = time.perf_counter() - t0
                r["toks"].append(tid)
                r["times"].append(dt)
                r["done"] = tid in eos
                yield {"type": "token", "side": side, "step": step, "text": tok.decode(r["toks"]), "ms": dt * 1e3,
                       "tok_s": len(r["times"]) / sum(r["times"])}
            if f["done"] and q["done"]:
                break
        n = min(len(f["toks"]), len(q["toks"]))
        agree = sum(a == b for a, b in zip(f["toks"][:n], q["toks"][:n])) / max(1, n)
        yield {"type": "summary", "fp16_tok_s": len(f["times"]) / max(1e-9, sum(f["times"])),
               "int8_tok_s": len(q["times"]) / max(1e-9, sum(q["times"])), "agreement": agree,
               "identical_prefix": next((i for i, (a, b) in enumerate(zip(f["toks"], q["toks"])) if a != b), n)}
        del res, f, q
    torch.cuda.empty_cache()


JOBS = {"quant": job_quant, "attention": job_attention, "ceilings": job_ceilings, "overlap": job_overlap,
        "generate": job_generate}


def saved_roofline() -> dict | None:
    """Last offline roofline run (results/cuda/roofline.json), shown until ceilings are measured live."""
    import json
    f = ROOT / "results" / "cuda" / "roofline.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    c = r["ceilings"]
    return {"fp32_gflops": c["fp32_gflops_measured"], "read_gbps": c["dram_gbps_measured"]["read"],
            "spec_gbps": c["dram_gbps_spec"], "spec_gflops": c["fp32_gflops_spec_base_clock"],
            "points": [{"name": q["kernel"], "family": q["family"], "ai": q["ai"], "gflops": q["gflops"]}
                       for q in r["points"]]}


# --------------------------------------------------------------------------- 7. experiment results (static)

SETTINGS = [  # id, label, detail, report dir (Linux block-device counter, 3 reps each)
    ("opt256", "OPT-1.3B", "256 MB RAM tier, 2K context", "report_ram256_linux"),
    ("opt1000", "OPT-1.3B, 1000-token chats", "256 MB RAM tier", "report_ram256_ctx1000_linux"),
    ("qwen", "Qwen2.5-0.5B (GQA)", "short chats", "report_qwen_linux_bytes_written"),
    ("qwenlong", "Qwen2.5-0.5B, long documents", "8-12K-token documents", "report_qwen_long_linux_bytes_written"),
]


def results_summary() -> dict:
    """The SSD-wear campaign + real-chat sweep + quantization quality, for the overview page."""
    import csv
    import json
    import statistics
    out = {"settings": [], "quality": None}
    final = ROOT / "results" / "final"
    for sid, label, detail, rep in SETTINGS:
        f = final / rep / "summary.csv"
        if not f.exists():
            continue
        pol = {}
        for r in csv.DictReader(open(f, encoding="utf-8")):
            def num(k):
                try:
                    return float(r[k])
                except (KeyError, ValueError):
                    return None
            pol[r["policy"]] = {"saved_pct": num("writes_saved_pct"), "saved_err": num("writes_saved_err"),
                                "slowdown_pct": num("slowdown_pct"), "slowdown_err": num("slowdown_err"),
                                "gb_per_chat": num("gb_per_chat"), "years_to_tbw": num("years_to_tbw"),
                                "ssd_hits": num("ssd_hits"), "virt_amp": num("virt_amplification")}
        out["settings"].append({"id": sid, "label": label, "detail": detail, "kind": "measured",
                                "source": "real model, Linux block-device counter, 3 repetitions",
                                "policies": pol})
    t = ROOT / "results" / "trace" / "trace.csv"
    if t.exists():
        rows = [r for r in csv.DictReader(open(t, encoding="utf-8")) if r["workload"].startswith("wildchat")]
        by: dict = {}
        for r in rows:
            by.setdefault(r["policy"], []).append(r)
        base = statistics.fmean(float(r["app_bytes_written"]) for r in by.get("write_through", []))
        base_hits = statistics.fmean(float(r["ssd_hits"]) for r in by.get("write_through", []))
        pol = {}
        for p, rs in by.items():
            w = statistics.fmean(float(r["app_bytes_written"]) for r in rs)
            pol[p] = {"saved_pct": 100 * (1 - w / base) if base else None, "saved_err": None,
                      "slowdown_pct": None, "gb_per_chat": w / 2**30 / max(1, statistics.fmean(
                          float(r["num_conversations"]) for r in rs)),
                      "years_to_tbw": None,
                      "hits_kept_pct": 100 * statistics.fmean(float(r["ssd_hits"]) for r in rs) / base_hits
                      if base_hits else None}
        out["settings"].append({"id": "wildchat", "label": "Real ChatGPT chats (WildChat)",
                                "detail": f"{len(rows) // max(1, len(by))} x 120 real conversations",
                                "kind": "counts", "source": "real conversations, write counts (sim engine)",
                                "policies": pol})
    q = ROOT / "results" / "prelim" / "quality_opt-1.3b.json"
    if q.exists():
        d = json.loads(q.read_text())
        out["quality"] = {k: {"top1_pct": 100 * v["top1_agree"],
                              "ppl_delta_pct": 100 * (v["ppl_lossy"] / v["ppl_exact"] - 1), "samples": v["samples"]}
                          for k, v in d["results"].items()}
        out["quality"]["model"] = d["model"]
    return out


def _gpu_summary() -> dict | None:
    """Recorded GPU results (results/cuda/*.json) for the GPU tab."""
    import json
    d = ROOT / "results" / "cuda"
    out = {}
    try:
        b = json.loads((d / "bench.json").read_text())
        big = "opt-1.3b x16 blocks (1024 tok, 192 MiB)"
        out["ladder"] = [{"op": k["op"], "method": k["method"], "variant": k.get("variant"), "gbps": k["gbps"]}
                         for k in b["kernels"] if k["shape"] == big]
        out["assembly"] = b["assembly"]
        out["peak_gbps"] = b["device"]["peak_gbps"]
    except Exception:
        pass
    try:
        out["overlap"] = json.loads((d / "overlap.json").read_text())["rows"]
    except Exception:
        pass
    try:
        out["attention"] = [r for r in json.loads((d / "attention.json").read_text()) if r["tokens"] == 32768]
    except Exception:
        pass
    try:
        out["generate"] = json.loads((d / "generate.json").read_text())["rows"]
    except Exception:
        pass
    return out or None


def _predictor_summary() -> dict | None:
    import json
    f = ROOT / "results" / "predictor" / "predictor.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"features": d["features"],
            "workloads": {k: {"summary": v["summary"], "importance": v["importance"],
                              "train_examples": v["train_examples"], "train_pos_rate": v["train_pos_rate"],
                              "slices": len({r["slice"] for r in v["runs"]})}
                          for k, v in d["workloads"].items()}}


_results_summary_base = results_summary


def results_summary() -> dict:          # noqa: F811 - extends the version above
    out = _results_summary_base()
    out["gpu"] = _gpu_summary()
    out["predictor"] = _predictor_summary()
    return out
