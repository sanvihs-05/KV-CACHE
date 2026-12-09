"""The fast simulator must reproduce the file-writing runner's counts exactly (same store/policy code)."""
import contextlib
import io
import json

import pytest

from kvwear.config import load_config
from kvwear.engines import KNOWN_SHAPES
from kvwear.fastsim import simulate, workloads_like_runner
from kvwear.workload import FakeTokenizer

KEYS = ["ram_hits", "ssd_hits", "misses", "ssd_admitted", "ssd_dropped", "app_ssd_writes", "app_bytes_written",
        "app_ssd_reads", "recomputed_tokens", "cached_tokens"]


@pytest.mark.parametrize("policy", ["write_through", "spill", "reuse", "oracle", "spill_int8", "reuse_int8",
                                    "learned", "learned_int8", "budget_int8", "no_ssd"])
def test_fastsim_matches_runner(tmp_path, policy):
    from kvwear.runner import main
    model = "facebook/opt-125m"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(["--config", "configs/smoke.yaml", "--engine", "sim", "--policy", policy, "--quiet",
              "--run-id", f"fs-{policy}", "--set", f"results_dir={tmp_path}",
              "--set", f"store.offload_dir={tmp_path}/off", "--set", f"engine.model={model}",
              "--set", "engine.sim_decode_s_per_token=0", "--set", "engine.sim_prefill_s_per_token=0",
              "--set", "store.ram_mb=4", "--set", "store.async_writes=false"])
    run = json.loads([l for l in buf.getvalue().splitlines() if l.startswith("KVWEAR_RESULT")][0].split(" ", 1)[1])
    cfg = load_config("configs/smoke.yaml", [])
    wl, train = workloads_like_runner(cfg.workload, FakeTokenizer(), 2048)
    L, H, D = KNOWN_SHAPES[model]
    fast = simulate(wl, train, policy, block_tokens=cfg.store.block_tokens, bytes_per_token=L * 2 * H * D * 2,
                    shape_lhd=(L, H, D), ram_mb=4, ssd_gb=cfg.store.ssd_gb)
    for k in KEYS:
        assert fast[k] == run[k], (k, fast[k], run[k])


def test_learned_model_trains_and_ranks():
    from kvwear.learned import FEATURES, collect_examples, fit_logistic
    from kvwear.policy import ContinuationModel
    from kvwear.workload import turn_gap_stats
    cfg = load_config("configs/default.yaml", [])
    _, train = workloads_like_runner(cfg.workload, FakeTokenizer(), 2048)
    counts, gaps = turn_gap_stats(train)
    X, y = collect_examples(train, 64, 20, ContinuationModel(counts, gaps))
    assert X.shape == (len(y), len(FEATURES)) and 0 < y.mean() < 1
    m = fit_logistic(X, y)
    assert m.train_acc > max(y.mean(), 1 - y.mean()) - 0.02         # at least the majority-class rate
    assert set(m.importance()) == set(FEATURES)
