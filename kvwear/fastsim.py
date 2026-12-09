"""Fast, exact policy simulator: the real TieredKVStore and admission code, no KV data, no files.

Admission, hits, misses and SSD write counts depend only on the token trace (block hashes), the
block geometry and the tier capacities, never on KV values. This module drives the *same*
TieredKVStore / Policy objects as kvwear.runner, but blocks are placeholders that only carry their
size, and the SSD tier keeps an in-memory index instead of files (bytes = the codec's exact encoded
size). A run that takes minutes with the sim engine takes about a second here, so thresholds and
policies can be swept on many trace slices. tests/test_fastsim.py checks it reproduces the
file-writing runner's counts exactly.

    from kvwear.fastsim import simulate
    r = simulate(workload, train_workload, "reuse_int8", block_tokens=64, bytes_per_token=196608,
                 ram_mb=256, ssd_gb=20)
"""
from __future__ import annotations

import tempfile
import threading
from collections import OrderedDict

from .blocks import block_hashes
from .codecs import _header, _pick_group
from .policy import ContinuationModel, RequestContext, make_policy
from .store import SsdTier, TierStats, TieredKVStore
from .workload import turn_gap_stats


class Blk:
    """Placeholder block: only its logical fp16 size and shape matter to the store."""
    __slots__ = ("nbytes", "shape")

    def __init__(self, nbytes: int, shape: tuple):
        self.nbytes, self.shape = nbytes, shape


def encoded_size(codec, shape: tuple) -> int:
    """Exact size of codec.encode() for a block of this shape (no compression)."""
    n = 1
    for s in shape:
        n *= s
    g = _pick_group(shape[-1], codec.group)
    hdr = len(_header(codec.method, shape, g, 0))
    if codec.compress:
        raise ValueError("fastsim cannot predict compressed sizes; use the runner")
    if codec.method == "fp16":
        return hdr + 2 * n
    if codec.method == "int8":
        return hdr + 2 * (n // g) + n
    return hdr + 4 * (n // g) + (n + 1) // 2


class NullSsd(SsdTier):
    """SsdTier with the same index, LRU capacity and counters, but no files."""

    def __init__(self, capacity_bytes: int, codec):
        self.root, self.capacity, self.codec = None, capacity_bytes, codec
        self.read_encoded = False
        self.fsync = self.bypass = False
        self.index: OrderedDict[str, int] = OrderedDict()
        self.pending, self.pending_bytes, self.max_pending = {}, 0, 0
        self.used = 0
        self.stats = TierStats()
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.pool = None
        self.errors = []
        self.blocks: dict = {}

    def _do_write(self, h, arr):
        size = encoded_size(self.codec, arr.shape)
        s = self.stats
        s.writes += 1
        s.bytes_written += size
        s.raw_bytes_written += arr.nbytes
        if h in self.index:
            self.used += size - self.index[h]
            self.index[h] = size
            self.blocks[h] = arr
            s.peak_bytes = max(s.peak_bytes, self.used)
            self._evict_locked()

    def _unlink(self, h):
        self.blocks.pop(h, None)

    def read(self, h):
        if h not in self.index:
            return None
        self.index.move_to_end(h)
        self.stats.reads += 1
        self.stats.bytes_read += self.index[h]
        return self.blocks.get(h)


def simulate(wl, train_wl, policy: str, *, block_tokens: int, bytes_per_token: int, shape_lhd: tuple,
             ram_mb: float, ssd_gb: float = 20, learned=None) -> dict:
    """Run one policy over a workload with the real store / policy code. Returns store.summary() +
    token counts. `shape_lhd` = (layers, kv_heads, head_dim) for the block shape. `learned` may be
    a pre-trained LearnedModel (else trained on train_wl when the policy needs it)."""
    from .runner import future_uses
    B = block_tokens
    counts, gaps = turn_gap_stats(train_wl)
    cont = ContinuationModel(counts, gaps)
    block_bytes = bytes_per_token * B
    from .policy import PRESETS
    if PRESETS.get(policy, policy).split("/")[0].split("@")[0] in ("learned", "budget"):
        if learned is None:
            from .learned import train_learned
            learned = train_learned(train_wl, B, int(ram_mb * 2**20) // block_bytes, cont)
    pol = make_policy(policy, continuation=cont, future=future_uses(wl.requests, B), learned=learned)
    with tempfile.TemporaryDirectory() as tmp:
        store = TieredKVStore(pol, tmp, ram_bytes=int(ram_mb * 2**20), ssd_bytes=int(ssd_gb * 2**30),
                              async_writes=False)
        store.ssd = NullSsd(int(ssd_gb * 2**30), pol.codec)
        L, H, D = shape_lhd
        shape = (L, 2, H, B, D)
        cached = recomputed = 0
        for r in wl.requests:
            hashes = block_hashes(r.prompt_ids, B)
            store.begin_request(RequestContext(r.index, r.conv_id, r.turn, r.has_doc), hashes)
            blocks = store.lookup_prefix(hashes)
            if len(blocks) * B >= len(r.prompt_ids):        # same rule as the runner
                blocks = blocks[:-1]
            n_cached = len(blocks) * B
            cached += n_cached
            recomputed += len(r.prompt_ids) - n_cached
            for h in hashes[len(blocks):]:
                store.put(h, Blk(block_bytes, shape))
        out = store.summary()
    out.update({"cached_tokens": cached, "recomputed_tokens": recomputed,
                "prompt_tokens": sum(len(r.prompt_ids) for r in wl.requests), "num_requests": len(wl.requests),
                "num_conversations": len(wl.conversations)})
    return out


def workloads_like_runner(wcfg, tok, max_context: int, gen_tokens: int | None = None):
    """(evaluation workload, training workload) exactly as kvwear.runner builds them."""
    import copy
    from .runner import make_workload
    w = copy.deepcopy(wcfg)
    w.max_context_tokens = min(w.max_context_tokens, max_context - (gen_tokens or w.gen_tokens))
    wl = make_workload(w, tok)
    t = copy.deepcopy(w)
    t.seed = w.seed + 10_007
    t.num_conversations = max(w.num_conversations, 60)
    if w.source == "trace":
        from .trace import count_conversations
        t.trace_skip = w.trace_skip + w.num_conversations
        t.num_conversations = min(t.num_conversations, count_conversations(w.trace_path) - t.trace_skip)
    return wl, make_workload(t, tok)
