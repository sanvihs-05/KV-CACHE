"""CUDA kernels: bit-exact against the CPU codec, batched assembly, store integration.

Skipped automatically on machines without a GPU or without nvcc."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kvwear import cuda as kvcuda  # noqa: E402

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and kvcuda.available()),
                                reason="needs a CUDA GPU and nvcc")

from kvwear.codecs import Codec, EncodedBlock  # noqa: E402


def _block(shape, seed=0, scale=2.0):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal(shape) * scale).astype(np.float16)
    a.reshape(-1, shape[-1])[0] = 0                     # an all-zero group (scale 0 -> 1)
    a.reshape(-1, shape[-1])[1] = np.float16(0.5)       # a constant group (max == min)
    a.reshape(-1)[7] = np.float16(65504)                # extreme value
    return a


SHAPES = [(2, 2, 4, 64, 64), (1, 2, 2, 64, 128), (3, 2, 1, 8, 32), (1, 2, 1, 3, 16), (1, 1, 1, 5, 256)]


@pytest.mark.parametrize("method", ["int8", "int4"])
@pytest.mark.parametrize("variant", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("shape", SHAPES)
def test_encode_is_byte_identical_to_cpu(method, variant, shape):
    arr = _block(shape, seed=variant)
    cpu = Codec(method).encode(arr)
    gpu = Codec(method, device="cuda")
    gpu._gpu.variant = variant
    assert gpu.encode(arr) == cpu


@pytest.mark.parametrize("method", ["int8", "int4"])
@pytest.mark.parametrize("shape", SHAPES)
def test_decode_is_identical_to_cpu(method, shape):
    arr = _block(shape, seed=3)
    data = Codec(method).encode(arr)
    blk = EncodedBlock(bytearray(data))
    payload = torch.frombuffer(bytearray(blk.payload), dtype=torch.uint8).cuda()
    out = kvcuda.GpuCodec.dequantize_device(payload, arr.size, blk.group, method)
    np.testing.assert_array_equal(out.cpu().numpy().reshape(shape), Codec.decode(data))


def test_compressed_codec_roundtrip_on_gpu():
    arr = _block((2, 2, 2, 64, 64), seed=5)
    a = Codec("int8", compress="zlib").encode(arr)
    b = Codec("int8", compress="zlib", device="cuda").encode(arr)
    assert a == b


@pytest.mark.parametrize("ttot_blocks", [1, 5])
def test_block_loader_matches_cpu_concatenate(ttot_blocks):
    shape = (3, 2, 4, 16, 64)
    blocks, ref = [], []
    for i in range(ttot_blocks):
        arr = _block(shape, seed=10 + i)
        kind = ["fp16_ram", "int8", "int4", "fp16_ssd"][i % 4]
        if kind == "fp16_ram":
            blocks.append(arr)
            ref.append(arr)
        else:
            m = "fp16" if kind == "fp16_ssd" else kind
            data = bytearray(Codec(m).encode(arr))
            blocks.append(EncodedBlock(data))
            ref.append(Codec.decode(data))
    out = kvcuda.BlockLoader().assemble(blocks)
    torch.cuda.synchronize()
    np.testing.assert_array_equal(out.cpu().numpy(), np.concatenate(ref, axis=3))


def test_block_loader_with_zstd_blocks():
    pytest.importorskip("zstandard")
    shape = (2, 2, 2, 16, 64)
    arrs = [_block(shape, seed=s) for s in (1, 2)]
    datas = [bytearray(Codec("int4", compress="zstd").encode(a)) for a in arrs]
    out = kvcuda.BlockLoader().assemble([EncodedBlock(d) for d in datas])
    np.testing.assert_array_equal(out.cpu().numpy(), np.concatenate([Codec.decode(d) for d in datas], axis=3))


def test_store_writes_identical_files_with_gpu_codec(tmp_path):
    from kvwear.blocks import block_hashes
    from kvwear.policy import RequestContext, make_policy
    from kvwear.store import TieredKVStore

    def run(device, root):
        pol = make_policy("spill_int8")
        pol.codec.to_device(device)
        st = TieredKVStore(pol, root, ram_bytes=2**20, ssd_bytes=2**30, async_writes=False,
                           read_encoded=(device == "cuda"))
        ids = list(range(64 * 12))
        hs = block_hashes(ids, 64)
        st.begin_request(RequestContext(0, 0, 1, False), hs)
        for i, h in enumerate(hs):
            st.put(h, _block((2, 2, 4, 64, 64), seed=i))
        got = st.lookup_prefix(hs)                    # some come back from the SSD
        st.close()
        files = {p.name: p.read_bytes() for p in root.rglob("*.kvb")}
        return st.summary(), files, got

    s_cpu, f_cpu, got_cpu = run("cpu", tmp_path / "cpu")
    s_gpu, f_gpu, got_gpu = run("cuda", tmp_path / "gpu")
    assert f_cpu and f_cpu == f_gpu
    assert s_cpu["app_bytes_written"] == s_gpu["app_bytes_written"]
    assert s_cpu["ssd_hits"] == s_gpu["ssd_hits"] > 0
    assert any(isinstance(b, EncodedBlock) for b in got_gpu)
    for a, b in zip(got_cpu, got_gpu):
        b = b if isinstance(b, np.ndarray) else b.to_numpy()
        np.testing.assert_array_equal(a, b)


def test_runner_sim_engine_same_writes_with_gpu_codec(tmp_path):
    from kvwear.runner import main
    import json, io, contextlib

    def run(dev):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["--config", "configs/smoke.yaml", "--engine", "sim", "--policy", "spill_int4",
                  "--run-id", f"cuda-{dev}", "--quiet",
                  "--set", f"results_dir={tmp_path}", "--set", f"store.offload_dir={tmp_path}/off_{dev}",
                  "--set", f"store.codec_device={dev}", "--set", "engine.sim_decode_s_per_token=0",
                  "--set", "engine.sim_prefill_s_per_token=0"])
        line = [l for l in buf.getvalue().splitlines() if l.startswith("KVWEAR_RESULT")][0]
        return json.loads(line.split(" ", 1)[1])

    a, b = run("cpu"), run("cuda")
    assert a["app_bytes_written"] == b["app_bytes_written"] > 0
    assert b["codec_device"] == "cuda"


@pytest.mark.parametrize("hq,hkv,d", [(4, 4, 64), (14, 2, 64), (8, 2, 128), (16, 2, 64), (12, 4, 128)])
@pytest.mark.parametrize("tokens", [64, 200, 1000])
def test_paged_int8_attention_matches_reference(hq, hkv, d, tokens):
    from kvwear.cuda.attention import PagedInt8KV, dense_fp16_decode, reference
    rng = np.random.default_rng(tokens)
    L, Tb = 2, 64
    nblk = (tokens + Tb - 1) // Tb
    kv = rng.standard_normal((L, 2, hkv, nblk * Tb, d), dtype=np.float32).astype(np.float16)
    datas = [bytearray(Codec("int8").encode(np.ascontiguousarray(kv[:, :, :, i * Tb:(i + 1) * Tb])))
             for i in range(nblk)]
    paged = PagedInt8KV.from_payloads(datas)
    q = torch.randn(hq, d, dtype=torch.float16, device="cuda")
    deq = np.concatenate([Codec.decode(x) for x in datas], axis=3)   # what the kernel "sees"
    for layer in range(L):
        Kd = torch.from_numpy(np.ascontiguousarray(deq[layer, 0, :, :tokens])).cuda()
        Vd = torch.from_numpy(np.ascontiguousarray(deq[layer, 1, :, :tokens])).cuda()
        ref = reference(q, Kd, Vd)
        for variant in (1, 2, 3):
            out = paged.decode(q, layer, tokens=tokens, variant=variant).float()
            assert ((out - ref).norm() / ref.norm()).item() < 2e-3, variant
        dense = dense_fp16_decode(q, Kd, Vd).float()
        assert ((dense - ref).norm() / ref.norm()).item() < 2e-3


def _paged_case(hq, hkv, d, g, tokens, layers=2, seed=0):
    from kvwear.cuda.attention import PagedInt8KV
    rng = np.random.default_rng(seed + tokens)
    Tb = 64
    nblk = (tokens + Tb - 1) // Tb
    kv = (rng.standard_normal((layers, 2, hkv, nblk * Tb, d), dtype=np.float32) * 1.5).astype(np.float16)
    codec = Codec("int8", group=g)
    datas = [bytearray(codec.encode(np.ascontiguousarray(kv[:, :, :, i * Tb:(i + 1) * Tb]))) for i in range(nblk)]
    deq = np.concatenate([Codec.decode(x) for x in datas], axis=3)
    q = (torch.randn(hq, d, device="cuda") * 1.5).half()
    return PagedInt8KV.from_payloads(datas), deq, q


@pytest.mark.parametrize("hq,hkv,d,g", [(14, 2, 64, 64), (8, 2, 128, 64), (12, 4, 128, 128), (32, 2, 64, 64),
                                        (6, 3, 64, 64)])
@pytest.mark.parametrize("tokens", [16, 200, 1000, 4100])
@pytest.mark.parametrize("variant", [4, 5])
def test_tensor_core_attention_matches_reference(hq, hkv, d, g, tokens, variant):
    """v4 (WMMA) and v5 (mma.sync): fp16 tensor-core math, so a looser bound than the fp32 kernels."""
    from kvwear.cuda.attention import reference
    paged, deq, q = _paged_case(hq, hkv, d, g, tokens)
    for layer in range(2):
        Kd = torch.from_numpy(np.ascontiguousarray(deq[layer, 0, :, :tokens])).cuda()
        Vd = torch.from_numpy(np.ascontiguousarray(deq[layer, 1, :, :tokens])).cuda()
        ref = reference(q, Kd, Vd)
        for tps in (None, 64, 1024):                     # default, many splits, few splits
            out = paged.decode(q, layer, tokens=tokens, variant=variant, tps=tps).float()
            assert torch.isfinite(out).all()
            assert ((out - ref).norm() / ref.norm()).item() < 4e-3, (variant, tps)


def test_choose_kernel_picks_v5_for_gqa_and_v2_for_mha():
    from kvwear.cuda.attention import choose_kernel
    assert choose_kernel(14, 2, 32768, 64, 64, 64)[0] == 5
    assert choose_kernel(32, 8, 4096, 128, 64, 64)[0] == 5
    assert choose_kernel(32, 32, 32768, 64, 64, 64)[0] == 2
    assert choose_kernel(14, 2, 32768, 64, 32, 64)[0] == 3          # g=32: v5 not eligible
    v, tps = choose_kernel(14, 2, 32768, 64, 64, 64)
    assert tps % 64 == 0 and 64 <= tps <= 8192


def test_kernel_attributes_report():
    e = kvcuda.ext()
    rows = e.kernel_attributes()
    names = [r["name"] for r in rows]
    assert any("v5 mma.sync" in n for n in names) and any("quant_int8 v4" in n for n in names)
    for r in rows:
        assert r["regs"] > 0 and r["blocks_per_sm"] >= 1, r
    p = e.device_props(0)
    assert p["sms"] > 0 and p["regs_per_sm"] >= 32768


def test_roofline_ceiling_kernels_run():
    e = kvcuda.ext()
    out = e.peak_fp32(8, 64)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    src = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device="cuda")
    dst = torch.zeros_like(src)
    e.stream_bench(1, src, dst, 64)                           # copy
    torch.cuda.synchronize()
    assert torch.equal(src, dst)
    e.stream_bench(2, src, dst, 64)                           # write
    e.stream_bench(0, src, dst, 64)                           # read
    torch.cuda.synchronize()


def test_int8_gpu_cache_append_and_gather_roundtrip():
    from kvwear.cuda.int8_cache import Int8GpuCache, cache_ext
    hkv, d, tmax = 2, 64, 300
    c = Int8GpuCache(layers=1, hkv=hkv, head_dim=d, max_tokens=tmax)
    ks, vs = [], []
    for t in (100, 1, 37):                                   # prefill, decode step, chunk
        k = torch.randn(1, hkv, t, d, dtype=torch.float16, device="cuda")
        v = torch.randn(1, hkv, t, d, dtype=torch.float16, device="cuda")
        c.update(k, v, 0)
        ks.append(k[0]); vs.append(v[0])
    T = c.get_seq_length(0)
    assert T == 138
    assert c.tmax % 64 == 0 and c.tmax >= tmax              # capacity rounded up for the v5 kernel
    kd, vd = cache_ext().gather_int8(c.buf[0], hkv, T, d, c.tmax, c.g)
    kref = torch.cat(ks, 1).cpu().numpy()
    vref = torch.cat(vs, 1).cpu().numpy()
    # same quantization as the CPU codec, row by row
    for ref, got in ((kref, kd), (vref, vd)):
        exp = Codec.decode(Codec("int8").encode(ref.reshape(1, 1, hkv, T, d))).reshape(hkv, T, d)
        np.testing.assert_array_equal(got.cpu().numpy(), exp)


def test_int8_gpu_cache_decode_matches_reference():
    from kvwear.cuda.attention import reference
    from kvwear.cuda.int8_cache import Int8GpuCache, cache_ext
    hkv, hq, d, T = 2, 14, 64, 777
    c = Int8GpuCache(layers=2, hkv=hkv, head_dim=d, max_tokens=1024)
    for layer in range(2):
        c.update(torch.randn(1, hkv, T, d, dtype=torch.float16, device="cuda"),
                 torch.randn(1, hkv, T, d, dtype=torch.float16, device="cuda"), layer)
    q = torch.randn(hq, d, dtype=torch.float16, device="cuda")
    for layer in range(2):
        kd, vd = cache_ext().gather_int8(c.buf[layer], hkv, T, d, c.tmax, c.g)
        ref = reference(q, kd, vd)
        out = c.decode(q, layer, 1 / 8).float()
        assert ((out - ref).norm() / ref.norm()).item() < 2e-3


# ---------------------------------------------------------------- closed int8 loop (store.gpu_kv=int8)

@pytest.mark.parametrize("hkv,d,g", [(2, 64, 64), (4, 128, 64), (2, 128, 128)])
def test_int8_cache_export_is_byte_identical_to_codec(hkv, d, g):
    """KV appended to the GPU int8 cache, exported as blocks == Codec('int8').encode of the same fp16."""
    from kvwear.cuda.int8_cache import Int8GpuCache
    L, T, Tb = 3, 192, 64
    kv = _block((L, 2, hkv, T, d), seed=hkv + d)
    c = Int8GpuCache(L, hkv, d, max_tokens=T + 40, group=g)
    for l in range(L):
        k = torch.from_numpy(kv[l, 0]).cuda().unsqueeze(0)
        v = torch.from_numpy(kv[l, 1]).cuda().unsqueeze(0)
        c.update(k[:, :, :100], v[:, :, :100], l)               # two appends: prefill chunk + rest
        c.update(k[:, :, 100:], v[:, :, 100:], l)
    got = c.export_blocks(0, T, Tb)
    codec = Codec("int8", group=g)
    assert len(got) == T // Tb
    for i, b in enumerate(got):
        assert bytes(b.data) == codec.encode(np.ascontiguousarray(kv[:, :, :, i * Tb:(i + 1) * Tb]))
    mid = c.export_blocks(64, 128, Tb)                           # an offset range
    assert bytes(mid[0].data) == bytes(got[1].data)


def test_int8_cache_load_blocks_roundtrip():
    """SSD-format blocks -> cache (no fp16 step) -> gather == CPU decode; re-export == the input bytes."""
    from kvwear.cuda.int8_cache import Int8GpuCache, cache_ext
    L, hkv, d, Tb, nb = 2, 2, 64, 64, 3
    kv = _block((L, 2, hkv, nb * Tb, d), seed=5)
    datas = [bytearray(Codec("int8").encode(np.ascontiguousarray(kv[:, :, :, i * Tb:(i + 1) * Tb]))) for i in range(nb)]
    c = Int8GpuCache(L, hkv, d, max_tokens=nb * Tb + 64)
    sent = c.load_blocks([EncodedBlock(x) for x in datas])
    assert c.get_seq_length(0) == nb * Tb
    assert sent == sum(len(memoryview(EncodedBlock(x).payload).cast("B")) for x in datas)
    deq = np.concatenate([Codec.decode(x) for x in datas], axis=3)
    for l in range(L):
        k, v = cache_ext().gather_int8(c.buf[l], hkv, nb * Tb, d, c.tmax, c.g)
        np.testing.assert_array_equal(k.cpu().numpy(), deq[l, 0])
        np.testing.assert_array_equal(v.cpu().numpy(), deq[l, 1])
    assert [bytes(b.data) for b in c.export_blocks(0, nb * Tb, Tb)] == [bytes(x) for x in datas]


def _tiny_hf(name):
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = tr.AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, local_files_only=True,
                                                        attn_implementation="sdpa").cuda().eval()
    except Exception as e:                                      # pragma: no cover - not downloaded
        pytest.skip(f"{name} not in the local HF cache: {e}")
    return tok, model


@pytest.mark.parametrize("name", ["facebook/opt-125m", "Qwen/Qwen2.5-0.5B-Instruct"])
def test_int8_cache_decode_follows_fp16_model(name):
    """Prefill + 12 teacher-forced decode steps on the int8 GPU cache (OPT: per-layer hook, Qwen:
    AttentionInterface) track the fp16 DynamicCache run: logits within a few percent, same greedy token
    wherever fp16 is not a near-tie. (Real text: a repetitive prompt makes many near-ties.)"""
    from transformers import DynamicCache
    from kvwear.cuda.int8_cache import Int8GpuCache, use_int8_attention
    tok, model = _tiny_hf(name)
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")[:3000]
    ids = torch.tensor([tok(text)["input_ids"]], device="cuda")
    outs = {}
    with torch.inference_mode():
        for kind in ("fp16", "int8"):
            cache = DynamicCache() if kind == "fp16" else Int8GpuCache.for_model(model, ids.shape[1] + 20)
            ctx = use_int8_attention(model, cache) if kind == "int8" else __import__("contextlib").nullcontext()
            toks, logits = [], []
            with ctx:
                out = model(input_ids=ids, past_key_values=cache, use_cache=True)
                for _ in range(12):
                    nxt = out.logits[:, -1:].argmax(-1)
                    toks.append(nxt.item())
                    logits.append(out.logits[0, -1].float())
                    out = model(input_ids=nxt if kind == "fp16" else torch.tensor([[outs["fp16"][0][len(toks) - 1]]],
                                                                                  device="cuda"),
                                past_key_values=cache, use_cache=True)
            outs[kind] = (toks, torch.stack(logits))
    a, b = outs["fp16"], outs["int8"]
    rel = ((a[1] - b[1]).norm(dim=-1) / a[1].norm(dim=-1)).max().item()
    assert rel < 0.15, rel
    top2 = torch.topk(a[1], 2, dim=-1).values
    clear = (top2[:, 0] - top2[:, 1]) > 0.5                       # fp16 has a clear winner
    same = a[1].argmax(-1) == b[1].argmax(-1)
    assert bool(same[clear].all()), (a[0], b[0])


def test_runner_hf_int8_loop_same_admission_as_cuda_path(tmp_path):
    """Real model (OPT-125m): gpu_kv=int8 makes exactly the same hit / admission / write decisions as
    the fp16 GPU path, writes the same number of bytes (int8 blocks have a fixed size), and moves
    fewer bytes over PCIe."""
    _tiny_hf("facebook/opt-125m")
    from kvwear.runner import main
    import json, io, contextlib

    def run(kv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["--config", "configs/smoke.yaml", "--engine", "hf", "--policy", "spill_int8",
                  "--run-id", f"loop-{kv}", "--quiet",
                  "--set", "engine.model=facebook/opt-125m", "--set", f"results_dir={tmp_path}",
                  "--set", f"store.offload_dir={tmp_path}/off_{kv}", "--set", "store.ram_mb=2",
                  "--set", "store.codec_device=cuda", "--set", f"store.gpu_kv={kv}",
                  "--set", "store.async_writes=false"])
        line = [l for l in buf.getvalue().splitlines() if l.startswith("KVWEAR_RESULT")][0]
        return json.loads(line.split(" ", 1)[1])

    a, b = run("fp16"), run("int8")
    for k in ("ram_hits", "ssd_hits", "misses", "ssd_admitted", "app_ssd_writes", "app_bytes_written",
              "cached_tokens"):
        assert a[k] == b[k], k
    assert b["ssd_hits"] > 0 and b["gpu_kv"] == "int8"
    assert b["pcie_bytes"] < a["pcie_bytes"]
