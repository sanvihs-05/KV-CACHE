"""Real-model engine on HF transformers.

Per turn: rebuild a DynamicCache from the reused KV blocks, prefill only the uncached
tokens (in chunks, to fit a 4 GB GPU), greedily decode `gen_tokens`, then copy the KV of
the new full blocks back to host memory for the store.
"""
from __future__ import annotations

import time

import numpy as np

from ..workload import HFTokenizer
from . import TurnResult


def _cache_layers(cache):
    """(key, value) per layer, for any transformers cache flavour."""
    if isinstance(cache, (tuple, list)):
        return list(cache)
    if hasattr(cache, "layers") and cache.layers and hasattr(cache.layers[0], "keys"):
        return [(l.keys, l.values) for l in cache.layers]          # transformers >= 4.54
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return list(cache.to_legacy_cache())


class HFEngine:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.cfg = cfg
        self.device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
        dtype = getattr(torch, cfg.dtype)
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=dtype).to(self.device).eval()
        c = self.model.config
        self.layers = c.num_hidden_layers
        self.kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.max_context = getattr(c, "max_position_embeddings", 2048)
        self.tokenizer = HFTokenizer(cfg.model)
        gpu = torch.cuda.get_device_name(0) if self.device.startswith("cuda") else "cpu"
        self.description = f"hf:{cfg.model} on {gpu}"
        self.loader = None          # set by enable_gpu_loader(): CUDA cache assembly
        self.pcie_bytes = 0         # KV bytes moved host <-> GPU by this engine (load + extract)

    # SSD hits may arrive still quantized (EncodedBlock) once the GPU loader is on
    accepts_encoded = True

    def enable_gpu_loader(self) -> None:
        from ..cuda import BlockLoader
        if not self.device.startswith("cuda"):
            raise RuntimeError("the GPU loader needs a CUDA device")
        self.loader = BlockLoader()
        self.description += " +cuda-codec"

    int8_kv = False             # set by enable_int8_kv(): KV stays int8 from SSD to attention and back

    def enable_int8_kv(self, group: int, block_tokens: int) -> None:
        """Closed int8 loop: cached blocks are repacked (not decoded) into a GPU int8 cache, decode
        attention reads int8 directly, and new blocks leave the GPU as finished int8 payloads, so the
        writer thread has nothing left to quantize."""
        if not self.device.startswith("cuda"):
            raise RuntimeError("gpu_kv=int8 needs a CUDA device")
        if self.head_dim % 8 or self.head_dim % min(group, self.head_dim):
            raise RuntimeError("gpu_kv=int8 needs head_dim divisible by 8 and by the group size")
        self.int8_kv, self.int8_group, self.block_tokens = True, group, block_tokens
        self.description += " +int8-kv"
        self.pcie_bytes = 0

    @property
    def bytes_per_token(self) -> int:
        return self.layers * 2 * self.kv_heads * self.head_dim * 2

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def build_cache(self, blocks: list):
        from transformers import DynamicCache
        cache = DynamicCache()
        if not blocks:
            return cache
        if self.loader is not None:
            # CUDA path: one pinned H2D copy + one dequantize/scatter kernel for all blocks;
            # per-layer K/V are views of one contiguous tensor (no extra copies)
            t = self.loader.assemble(blocks, self.device)          # [L, 2, H, T, D]
            self.pcie_bytes += sum(b.nbytes if isinstance(b, np.ndarray) else len(memoryview(b.payload).cast("B"))
                                   for b in blocks)
            for l in range(t.shape[0]):
                cache.update(t[l, 0].unsqueeze(0), t[l, 1].unsqueeze(0), l)
            return cache
        blocks = [b if isinstance(b, np.ndarray) else b.to_numpy() for b in blocks]
        arr = np.concatenate(blocks, axis=3)                      # [L, 2, H, T, D]
        t = self.torch.from_numpy(arr).to(self.device, non_blocking=True)
        for l in range(t.shape[0]):
            cache.update(t[l, 0].unsqueeze(0).contiguous(), t[l, 1].unsqueeze(0).contiguous(), l)
        return cache

    def forward_prompt(self, ids: list[int], cache, start: int):
        """Run tokens ids[start:] through the model on top of `cache`. Returns (logits, cache)."""
        torch = self.torch
        chunk = max(self.cfg.prefill_chunk, 1)
        logits = None
        pos = start
        while pos < len(ids):
            end = min(pos + chunk, len(ids))
            inp = torch.tensor([ids[pos:end]], device=self.device)
            mask = torch.ones((1, end), dtype=torch.long, device=self.device)
            out = self.model(input_ids=inp, past_key_values=cache, attention_mask=mask, use_cache=True)
            cache, logits = out.past_key_values, out.logits
            pos = end
        return logits, cache

    def _run_turn_int8(self, prompt_ids, blocks, n_cached, gen_tokens, kv_range) -> TurnResult:
        from ..codecs import Codec, EncodedBlock
        from ..cuda.int8_cache import Int8GpuCache, use_int8_attention
        torch = self.torch
        with torch.inference_mode():
            self._sync()
            t0 = time.perf_counter()
            cache = Int8GpuCache.for_model(self.model, max_tokens=len(prompt_ids) + gen_tokens + 8,
                                           group=self.int8_group)
            # RAM-tier hits can be fp16 arrays (e.g. after a policy change); SSD/RAM int8 blocks are
            # used as they are. Quantizing here matches the codec bit for bit.
            enc = [b if isinstance(b, EncodedBlock) else EncodedBlock(bytearray(Codec("int8", group=self.int8_group)
                                                                                .encode(b))) for b in blocks]
            self.pcie_bytes += cache.load_blocks(enc)
            self._sync()
            t1 = time.perf_counter()
            with use_int8_attention(self.model, cache):
                logits, cache = self.forward_prompt(prompt_ids, cache, n_cached)
                self._sync()
                t2 = time.perf_counter()
                nxt = logits[:, -1:].argmax(-1)
                _ = nxt.item()
                ttft = time.perf_counter() - t0
                t3 = time.perf_counter()
                total = len(prompt_ids)
                for _step in range(max(gen_tokens - 1, 0)):
                    total += 1
                    mask = torch.ones((1, total), dtype=torch.long, device=self.device)
                    out = self.model(input_ids=nxt, past_key_values=cache, attention_mask=mask, use_cache=True)
                    cache = out.past_key_values
                    nxt = out.logits[:, -1:].argmax(-1)
                self._sync()
                t4 = time.perf_counter()
            s, e = kv_range
            new_blocks = cache.export_blocks(s, e, self.block_tokens) if e > s else []
            self.pcie_bytes += sum(len(b.data) for b in new_blocks)
            t5 = time.perf_counter()
            del cache
        empty = np.zeros((self.layers, 2, self.kv_heads, 0, self.head_dim), np.float16)
        return TurnResult(t1 - t0, t2 - t1, ttft, t4 - t3, t5 - t4, empty, new_blocks)

    def run_turn(self, prompt_ids, blocks, n_cached, gen_tokens, kv_range) -> TurnResult:
        if self.int8_kv:
            return self._run_turn_int8(prompt_ids, blocks, n_cached, gen_tokens, kv_range)
        torch = self.torch
        with torch.inference_mode():
            self._sync()
            t0 = time.perf_counter()
            cache = self.build_cache(blocks)
            self._sync()
            t1 = time.perf_counter()
            logits, cache = self.forward_prompt(prompt_ids, cache, n_cached)
            self._sync()
            t2 = time.perf_counter()
            nxt = logits[:, -1:].argmax(-1)
            _ = nxt.item()                                        # first token is ready
            ttft = time.perf_counter() - t0
            t3 = time.perf_counter()
            total = len(prompt_ids)
            for _step in range(max(gen_tokens - 1, 0)):
                total += 1
                mask = torch.ones((1, total), dtype=torch.long, device=self.device)
                out = self.model(input_ids=nxt, past_key_values=cache, attention_mask=mask, use_cache=True)
                cache = out.past_key_values
                nxt = out.logits[:, -1:].argmax(-1)
            self._sync()
            t4 = time.perf_counter()
            s, e = kv_range
            if e > s:
                layers = _cache_layers(cache)
                k = torch.stack([kk[0, :, s:e] for kk, _ in layers])      # [L, H, T, D]
                v = torch.stack([vv[0, :, s:e] for _, vv in layers])
                kv = torch.stack([k, v], dim=1).to(torch.float16).cpu().numpy()
                self.pcie_bytes += kv.nbytes
            else:
                kv = np.zeros((self.layers, 2, self.kv_heads, 0, self.head_dim), np.float16)
            t5 = time.perf_counter()
            del cache
        return TurnResult(t1 - t0, t2 - t1, ttft, t4 - t3, t5 - t4, kv)
