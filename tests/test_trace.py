"""Real-trace workloads (kvwear/trace.py) on a synthetic trace file."""
import json

import pytest

from kvwear.config import WorkloadConfig
from kvwear.trace import load_trace_workload, trace_stats
from kvwear.workload import FakeTokenizer, turn_gap_stats


def make_trace(path, n=10):
    with open(path, "w") as f:
        for i in range(n):
            turns = [{"user": f"question {i} {t} " + "word " * (400 if i % 3 == 0 and t == 0 else 20),
                      "assistant": f"answer {i} {t} " + "text " * 50} for t in range(1 + i % 4)]
            f.write(json.dumps({"id": str(i), "turns": turns}) + "\n")


def load(path, **kw):
    cfg = WorkloadConfig(source="trace", trace_path=str(path), **kw)
    return load_trace_workload(cfg, FakeTokenizer(), skip=cfg.trace_skip)


def test_every_turn_once_and_last_turn_flag(tmp_path):
    p = tmp_path / "t.jsonl"
    make_trace(p)
    w = load(p, num_conversations=6)
    for c in w.conversations:
        turns = [r for r in w.requests if r.conv_id == c.conv_id]
        assert [r.turn for r in turns] == list(range(1, c.num_turns + 1))
        assert turns[-1].is_last_turn and not any(r.is_last_turn for r in turns[:-1])


def test_pasted_text_marks_doc_and_budget_holds(tmp_path):
    p = tmp_path / "t.jsonl"
    make_trace(p)
    w = load(p, num_conversations=6, max_context_tokens=500)
    assert w.conversations[0].kind == "doc_qa" and w.conversations[1].kind == "general"
    assert max(len(r.prompt_ids) for r in w.requests) <= 500


def test_skip_gives_disjoint_slice_and_stats_work(tmp_path):
    p = tmp_path / "t.jsonl"
    make_trace(p)
    a = load(p, num_conversations=4)
    b = load(p, num_conversations=4, trace_skip=4)
    assert a.conversations[0].user_ids != b.conversations[0].user_ids
    counts, gaps = turn_gap_stats(b)
    assert counts
    with pytest.raises(ValueError):
        load(p, num_conversations=8, trace_skip=4)                # only 6 left


def test_trace_stats(tmp_path):
    p = tmp_path / "t.jsonl"
    make_trace(p)
    s = trace_stats(str(p))
    assert s["conversations"] == 10 and 1 <= s["turns_mean"] <= 4


def test_runner_on_trace_with_sim_engine(tmp_path):
    """Full run on a trace: the predictor trains on a later slice; every policy sees the same trace."""
    import contextlib
    import io
    from kvwear.runner import main
    p = tmp_path / "t.jsonl"
    make_trace(p, n=30)

    def run(policy):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["--config", "configs/smoke.yaml", "--engine", "sim", "--policy", policy, "--quiet",
                  "--run-id", f"tr-{policy}", "--set", f"results_dir={tmp_path}",
                  "--set", f"store.offload_dir={tmp_path}/off_{policy}", "--set", "workload.source=trace",
                  "--set", f"workload.trace_path={p}", "--set", "workload.num_conversations=10",
                  "--set", "engine.model=facebook/opt-125m", "--set", "engine.sim_decode_s_per_token=0",
                  "--set", "engine.sim_prefill_s_per_token=0", "--set", "store.ram_mb=1"])
        line = [l for l in buf.getvalue().splitlines() if l.startswith("KVWEAR_RESULT")][0]
        return json.loads(line.split(" ", 1)[1])

    wt, ru, ns = run("write_through"), run("reuse"), run("no_ssd")
    assert wt["prompt_tokens"] == ru["prompt_tokens"] == ns["prompt_tokens"]
    assert ns["app_bytes_written"] == 0 and 0 < ru["app_bytes_written"] <= wt["app_bytes_written"]
