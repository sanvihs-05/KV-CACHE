"""Turn WildChat-1M into a kvwear trace file (JSONL, one conversation per line).

    pip install datasets
    python tools/prep_wildchat.py --out traces/wildchat_en.jsonl --limit 5000

Keeps English conversations with clean user/assistant alternation and no empty turns
(non-toxic only). The first conversations are the evaluation trace; later ones train the
reuse predictor (see workload.trace_skip in the config). WildChat-1M: allenai/WildChat-1M on
the Hugging Face Hub, ODC-BY licence.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="traces/wildchat_en.jsonl")
parser.add_argument("--limit", type=int, default=5000)
args = parser.parse_args()

ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)

kept = 0
with open(args.out, "w", encoding="utf-8") as f:
    for row in ds:
        if row["language"] != "English" or row.get("toxic"):
            continue
        msgs = row["conversation"]
        turns = []
        for u, a in zip(msgs[0::2], msgs[1::2]):
            if u["role"] != "user" or a["role"] != "assistant":
                break
            if not u["content"].strip() or not a["content"].strip():
                break
            turns.append({"user": u["content"], "assistant": a["content"]})
        if not turns:
            continue
        f.write(json.dumps({"id": row["conversation_hash"], "turns": turns}) + "\n")
        kept += 1
        if kept >= args.limit:
            break

print(f"wrote {kept} conversations to {args.out}", flush=True)
sys.stdout.flush()
os._exit(0)          # skip interpreter teardown: the streaming reader's threads can crash it
