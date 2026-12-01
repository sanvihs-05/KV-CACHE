"""GPU-resident int8 KV cache + int8 decode attention for HF transformers (Qwen2 / Llama-style models).

    from kvwear.cuda.int8_cache import Int8GpuCache, use_int8_attention
    cache = Int8GpuCache.for_model(model, max_tokens=32768)
    with use_int8_attention(model, cache):            # prefill: SDPA; decode: kvwear int8 kernel
        out = model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
        ...

Each layer's K/V live on the GPU in kvwear's int8 block format (one block per layer, capacity
`max_tokens`): half the memory of fp16, and the decode-attention kernel reads them directly
(no dequantize pass). New tokens are quantized in place by `append_int8` (kvcache_kernels.cu).
Prefill attention runs PyTorch SDPA on the fresh fp16 K/V; decode steps (one query token) run
`paged_int8_decode` from kvattn_kernels.cu.
"""
from __future__ import annotations

import contextlib
import math
import threading

import torch

from . import _HERE, _find_cuda_home, ext

_cache_ext = None
_lock = threading.Lock()


def cache_ext():
    global _cache_ext
    if _cache_ext is None:
        with _lock:
            if _cache_ext is None:
                import os
                os.environ.setdefault("CUDA_HOME", _find_cuda_home() or "")
                major, minor = torch.cuda.get_device_capability()
                os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
                from torch.utils.cpp_extension import load
                _cache_ext = load(name="kvwear_cuda_cache",
                                  sources=[str(_HERE / "kvcache_bindings.cpp"), str(_HERE / "kvcache_kernels.cu")],
                                  extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo", "--fmad=false"])
    return _cache_ext


import numpy as np

from . import PinnedBuffer

# shared pinned staging for block load / export (a cache is created per turn; pinned allocations
# are slow, so they are reused, guarded by a CUDA event)
_PIN = {"in": PinnedBuffer(), "out": PinnedBuffer(), "ev_in": None}

try:
    from transformers.cache_utils import Cache as _HFCache
except Exception:  # pragma: no cover
    _HFCache = object


class Int8GpuCache(_HFCache):
    """transformers Cache whose storage is int8 on the GPU (kvwear block format, group = 64)."""

    def __init__(self, layers: int, hkv: int, head_dim: int, max_tokens: int, device="cuda", group: int = 64):
        super().__init__()
        g = group if head_dim % group == 0 else head_dim
        max_tokens = -(-max_tokens // 64) * 64          # 16-token alignment for the v5 kernel
        self.layers, self.hkv, self.d, self.tmax, self.g = layers, hkv, head_dim, max_tokens, g
        self.groups = 2 * hkv * max_tokens * (head_dim // g)
        nbytes = 2 * self.groups + 2 * hkv * max_tokens * head_dim
        nbytes = (nbytes + 255) // 256 * 256
        self.buf = torch.empty((layers, nbytes), dtype=torch.uint8, device=device)
        self.offs = torch.zeros(1, dtype=torch.int64, device=device)
        self.lens = [0] * layers
        self._seen_tokens = 0

    @classmethod
    def for_model(cls, model, max_tokens: int, group: int = 64):
        c = model.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        hkv = getattr(c, "num_key_value_heads", None) or c.num_attention_heads      # OPT: MHA
        return cls(c.num_hidden_layers, hkv, hd, max_tokens, model.device, group)

    # --- kvwear blocks in / out, without leaving int8 (SSD -> GPU cache -> SSD)
    def _block_geometry(self, Tb: int):
        gpr = self.d // self.g
        rows = self.layers * 2 * self.hkv * Tb
        size = 2 * rows * gpr + rows * self.d                     # [scales][int8 values]
        return size, (size + 15) // 16 * 16

    def load_blocks(self, blocks) -> int:
        """Fill tokens [0, len(blocks)*Tb) of every layer from int8 KV blocks in kvwear's SSD format
        (EncodedBlock): one pinned host buffer, per-block async DMA, one repack kernel. The values
        are copied, not converted: the cache holds exactly the quantized bytes that were on the SSD.
        Returns the bytes sent over PCIe."""
        if not blocks:
            return 0
        L, two, H, Tb, D = blocks[0].shape
        if (L, H, D) != (self.layers, self.hkv, self.d):
            raise ValueError("block shape does not match the cache")
        size, step = self._block_geometry(Tb)
        if _PIN["ev_in"] is not None:
            _PIN["ev_in"].synchronize()             # the last load's DMA may still read this buffer
        total = step * len(blocks)
        pin = _PIN["in"].get(total)
        pin_np = pin.numpy()
        dev = torch.empty(total, dtype=torch.uint8, device=self.buf.device)
        for i, b in enumerate(blocks):
            if b.method != "int8" or b.group != self.g or tuple(b.shape) != (L, two, H, Tb, D):
                raise ValueError("load_blocks needs int8 blocks with the cache's group size")
            mv = memoryview(b.payload).cast("B")
            pin_np[i * step:i * step + size] = np.frombuffer(mv, dtype=np.uint8, count=size)
            dev[i * step:(i + 1) * step].copy_(pin[i * step:(i + 1) * step], non_blocking=True)
        boffs = torch.arange(0, total, step, dtype=torch.int64).to(self.buf.device, non_blocking=True)
        cache_ext().int8_blocks_xfer(self.buf, dev, boffs, self.hkv, Tb, self.d, self.g, self.tmax, 0, True)
        _PIN["ev_in"] = torch.cuda.Event()
        _PIN["ev_in"].record()
        n = len(blocks) * Tb
        self.lens = [n] * self.layers
        self._seen_tokens = n
        return len(blocks) * size

    def export_blocks(self, t0: int, t1: int, Tb: int) -> list:
        """Tokens [t0, t1) of every layer as int8 KV blocks in kvwear's SSD format (EncodedBlock):
        one repack kernel, one D2H copy. Byte-identical to Codec('int8').encode() of the same fp16
        values, because append_int8 already quantized them exactly like the codec."""
        from ..codecs import EncodedBlock, _header
        nb = (t1 - t0) // Tb
        if nb <= 0:
            return []
        size, step = self._block_geometry(Tb)
        dev = torch.empty(nb * step, dtype=torch.uint8, device=self.buf.device)
        boffs = torch.arange(0, nb * step, step, dtype=torch.int64, device=self.buf.device)
        cache_ext().int8_blocks_xfer(self.buf, dev, boffs, self.hkv, Tb, self.d, self.g, self.tmax, t0, False)
        pin = _PIN["out"].get(nb * step)
        pin.copy_(dev, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        pin_np = pin.numpy()
        hdr = _header("int8", (self.layers, 2, self.hkv, Tb, self.d), self.g, 0)
        return [EncodedBlock(bytearray(hdr) + pin_np[i * step:i * step + size].tobytes()) for i in range(nb)]

    # --- transformers Cache API
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        t0 = self.lens[layer_idx]
        k, v = key_states[0].contiguous(), value_states[0].contiguous()          # [Hkv, t, D]
        tnew = k.shape[1]
        cache_ext().append_int8(k, v, self.buf[layer_idx], self.tmax, t0, self.g)
        self.lens[layer_idx] = t0 + tnew
        if layer_idx == 0:
            self._seen_tokens += tnew
        if tnew > 1 and t0 > 0:
            # chunked prefill: attention needs the whole (dequantized) past plus the new rows
            kp, vp = cache_ext().gather_int8(self.buf[layer_idx], self.hkv, t0, self.d, self.tmax, self.g)
            return (torch.cat([kp, k], 1).unsqueeze(0), torch.cat([vp, v], 1).unsqueeze(0))
        return key_states, value_states                                           # decode ignores these

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        return self.lens[layer_idx or 0]

    def get_max_cache_shape(self):
        return None

    @property
    def nbytes(self) -> int:
        return self.buf.numel()

    def used_bytes(self) -> int:
        """Bytes that hold actual tokens (int8 values + fp16 scales)."""
        per_token = self.layers * 2 * self.hkv * (self.d + 2 * (self.d // self.g))
        return per_token * self.lens[0]

    def decode(self, q, layer_idx: int, scale: float):
        """q: [Hq, D] fp16 -> attention output [Hq, D] over the cached tokens of this layer."""
        T = self.lens[layer_idx]
        from .attention import choose_kernel
        variant, tps = choose_kernel(q.shape[0], self.hkv, T, self.d, self.g, self.tmax)
        return ext().paged_int8_decode(q, self.buf[layer_idx], self.offs, self.groups, 0, self.hkv, self.tmax, T,
                                       self.g, tps, scale, variant)


_ACTIVE: dict = {"cache": None}


def int8_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                           sliding_window=None, **kwargs):
    """transformers attention-interface function: int8 kernel for single-token decode, SDPA otherwise."""
    cache = _ACTIVE["cache"]
    B, Hq, qlen, D = query.shape
    if cache is not None and qlen == 1 and B == 1:
        scale = scaling if scaling is not None else 1.0 / math.sqrt(D)
        out = cache.decode(query[0, :, 0, :].contiguous(), module.layer_idx, scale)   # [Hq, D]
        return out.view(1, 1, Hq, D), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                  sliding_window=sliding_window, **kwargs)


_REGISTERED = False


def _opt_int8_forward(mod, orig):
    """OPT picks its attention class at construction (OPT_ATTENTION_CLASSES), so it cannot be
    rerouted through AttentionInterface. This wrapper takes over single-token decode steps on the
    int8 cache (projections -> append_int8 -> paged int8 kernel -> out_proj) and leaves
    everything else (prefill, which gets the dequantized past from Int8GpuCache.update) to `orig`."""
    def forward(hidden_states, past_key_value=None, attention_mask=None, layer_head_mask=None,
                output_attentions=False, position_ids=None, cache_position=None, **kw):
        cache = _ACTIVE["cache"]
        bsz, q_len, _ = hidden_states.size()
        if (cache is None or past_key_value is not cache or q_len != 1 or bsz != 1 or output_attentions
                or layer_head_mask is not None):
            return orig(hidden_states, past_key_value=past_key_value, attention_mask=attention_mask,
                        layer_head_mask=layer_head_mask, output_attentions=output_attentions,
                        position_ids=position_ids, cache_position=cache_position, **kw)
        H, D = mod.num_heads, mod.head_dim
        q = mod.q_proj(hidden_states).view(H, D)                       # unscaled: the kernel applies it
        k = mod.k_proj(hidden_states).view(1, 1, H, D).transpose(1, 2)
        v = mod.v_proj(hidden_states).view(1, 1, H, D).transpose(1, 2)
        cache.update(k, v, mod.layer_idx)
        out = cache.decode(q.contiguous(), mod.layer_idx, mod.scaling)  # [H, D]
        return mod.out_proj(out.view(1, 1, H * D)), None, past_key_value
    return forward


@contextlib.contextmanager
def use_int8_attention(model, cache: Int8GpuCache):
    """Route the model's decode attention to the int8 kernel while `cache` is active.
    Qwen2 / Llama-style models: through transformers' AttentionInterface. OPT: per-layer wrapper."""
    global _REGISTERED
    if getattr(model.config, "model_type", "") == "opt":
        attns = [layer.self_attn for layer in model.model.decoder.layers]
        for a in attns:
            a.forward = _opt_int8_forward(a, type(a).forward.__get__(a))
        _ACTIVE["cache"] = cache
        try:
            yield
        finally:
            _ACTIVE["cache"] = None
            for a in attns:
                del a.forward
        return
    from transformers import AttentionInterface
    if not _REGISTERED:
        AttentionInterface.register("kvwear_int8", int8_attention_forward)
        _REGISTERED = True
    old = model.config._attn_implementation
    model.config._attn_implementation = "kvwear_int8"
    _ACTIVE["cache"] = cache
    try:
        yield
    finally:
        _ACTIVE["cache"] = None
        model.config._attn_implementation = old
