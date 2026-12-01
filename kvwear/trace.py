"""Real multi-turn chat traces as a kvwear Workload.

The trace file is JSONL, one conversation per line, made by tools/prep_wildchat.py:
    {"id": "...", "turns": [{"user": "...", "assistant": "..."}, ...]}

Only the content and the turn structure are real. Turns are interleaved the same way
as the synthetic workload (`concurrency` chats open at once), so the two are comparable.
Every policy still sees the identical token trace.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .workload import SYSTEM_PROMPT, Conversation, Request, Workload, _build_prompt, _fit


def load_trace_workload(cfg, tok, skip: int = 0) -> Workload:
    """Conversations [skip, skip + num_conversations) of cfg.trace_path."""
    rows = []
    with open(Path(cfg.trace_path).expanduser(), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip or not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) == cfg.num_conversations:
                break
    if len(rows) < cfg.num_conversations:
        raise ValueError(f"trace has only {len(rows)} conversations after skip={skip}")

    sys_ids = _fit(tok, lambda n: SYSTEM_PROMPT * (n // 60 + 1), cfg.system_prompt_tokens)
    user_tag = tok.encode("\nUser:")
    asst_tag = tok.encode("\nAssistant:")
    cap = cfg.max_context_tokens // 2          # one huge paste must not fill the whole context

    convs = []
    for cid, row in enumerate(rows):
        raw = [tok.encode(t["user"]) for t in row["turns"]]
        has_doc = any(len(u) >= cfg.doc_min_tokens for u in raw)     # user pasted a long text (before the cap)
        users = [user_tag + u[:cap] for u in raw]
        replies = [asst_tag + tok.encode(t["assistant"])[:cap] for t in row["turns"]]
        kind = "doc_qa" if has_doc else "general"
        convs.append(Conversation(cid, kind, len(users), None, list(sys_ids), users, replies))

    # same interleaving as generate_workload
    rng = random.Random(cfg.seed)
    requests = []
    pending = list(range(len(convs)))
    active = []
    next_turn = {c.conv_id: 1 for c in convs}
    while pending or active:
        while pending and len(active) < cfg.concurrency:
            active.append(pending.pop(0))
        cid = rng.choice(active)
        conv = convs[cid]
        t = next_turn[cid]
        prompt = _build_prompt(conv, t, asst_tag, cfg.max_context_tokens)
        requests.append(Request(len(requests), cid, t, conv.kind, conv.kind == "doc_qa",
                                prompt, cfg.gen_tokens, t == conv.num_turns))
        next_turn[cid] = t + 1
        if t == conv.num_turns:
            active.remove(cid)
    return Workload(requests, convs)


def count_conversations(path: str) -> int:
    with open(Path(path).expanduser(), encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def trace_stats(path: str, limit: int | None = None) -> dict:
    """Shape of a trace file: conversation count, turns per conversation, text lengths (characters)."""
    turns, ulen, alen = [], [], []
    with open(Path(path).expanduser(), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            turns.append(len(row["turns"]))
            ulen += [len(t["user"]) for t in row["turns"]]
            alen += [len(t["assistant"]) for t in row["turns"]]
    n = len(turns)
    return {"conversations": n, "turns_mean": sum(turns) / max(1, n),
            "single_turn_frac": sum(t == 1 for t in turns) / max(1, n),
            "turns_ge5_frac": sum(t >= 5 for t in turns) / max(1, n),
            "user_chars_median": sorted(ulen)[len(ulen) // 2] if ulen else 0,
            "assistant_chars_median": sorted(alen)[len(alen) // 2] if alen else 0}
