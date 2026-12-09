"""Learned SSD admission: imitate the oracle with a small logistic-regression model.

The Bayesian ReuseAware policy predicts *whether the conversation returns* from three inputs (turn
index, has a pasted document, idle time) and gives every block of a conversation the same score.
On real chats it drops 27% of the blocks the oracle keeps (README §8.8). This module learns the
oracle's own decision instead:

  label     y = 1 iff the evicted block is looked up again later (exactly the oracle's rule)
  features  computed at eviction time from what an online policy can know:
              p_bayes       the Bayesian continuation estimate (the old policy, as one input)
              log_turn      log(1 + turn index of the owning conversation)
              has_doc       the conversation pasted a long text
              log_idle      log(1 + requests since the owner's last turn)
              shared        block is in >= 2 conversations' prompts (system prompt, shared docs)
              live          block is still inside some conversation's current context
              rel_pos       block position / prompt length in blocks (where in the context it sits)
              log_blocks    log(1 + prompt length in blocks) of the owner's last request
              log_age       log(1 + requests since the block was first created)
              log_uses      log(1 + times the block was requested)
  model     logistic regression (standardized features, L2, Newton/IRLS), trained on the
            evictions of a *training* trace (a different seed / later conversations), so the
            evaluated trace is never seen
  decision  write iff P(read again) >= threshold

Two deterministic rules wrap the model:
  * ghost list (from ReuseAware): a block that was dropped and then requested again is written
    next time (the filter corrects its own mistakes);
  * prefix consistency: a block whose predecessor block was dropped and never written can never
    be hit (prefix lookups stop at the first missing block), so it is not written either.

BudgetAdmission adds an endurance-budget controller on top of any scorer: the threshold adapts
online so that the admitted bytes track a target rate (e.g. derived from the SSD's TBW rating),
instead of a fixed 0.5.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .blocks import block_hashes
from .policy import ContinuationModel, RequestContext, ReuseAware

FEATURES = ["p_bayes", "log_turn", "has_doc", "log_idle", "shared", "live", "rel_pos", "log_blocks",
            "log_age", "log_uses"]


@dataclass
class LearnedModel:
    w: np.ndarray                      # [1 + len(FEATURES)]: bias first, then standardized-feature weights
    mean: np.ndarray
    std: np.ndarray
    n_train: int = 0
    pos_rate: float = 0.0
    train_acc: float = 0.0
    info: dict = field(default_factory=dict)

    def prob(self, x: np.ndarray) -> float:
        z = (x - self.mean) / self.std
        s = float(self.w[0] + z @ self.w[1:])
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, s))))

    def importance(self) -> dict:
        """Standardized coefficients: effect of +1 std of each feature on the log-odds."""
        return {f: float(c) for f, c in zip(FEATURES, self.w[1:])}


class FeatureTracker(ReuseAware):
    """ReuseAware's online state plus the extra per-block facts the features need."""

    def __init__(self, threshold: float = 0.5, model: ContinuationModel | None = None, **kw):
        super().__init__(threshold, model, **kw)
        self.first_seen: dict[str, int] = {}
        self.uses: dict[str, int] = {}
        self.pos: dict[str, tuple[int, int]] = {}
        self.parent: dict[str, str] = {}

    def observe_request(self, ctx, hashes):
        super().observe_request(ctx, hashes)
        n = len(hashes)
        for i, h in enumerate(hashes):
            self.first_seen.setdefault(h, ctx.index)
            self.uses[h] = self.uses.get(h, 0) + 1
            self.pos[h] = (i, n)
            if i > 0:
                self.parent.setdefault(h, hashes[i - 1])

    def features(self, h: str) -> np.ndarray:
        convs = self.block_convs.get(h, ())
        shared = float(len(convs) >= self.shared_min)
        best, live, turn, has_doc, idle = 0.0, 0.0, 0, 0.0, 0
        for c in convs:
            if h in self.conv_live.get(c, ()):
                live = 1.0
                t, hd, last = self.conv_state[c]
                p = self.model.p_return(t, hd, self.now - last)
                if p >= best:
                    best, turn, has_doc, idle = p, t, float(hd), self.now - last
        if not live and convs:                       # dead block: still describe its last owner
            c = max(convs, key=lambda c: self.conv_state.get(c, (0, False, -1))[2])
            t, hd, last = self.conv_state.get(c, (0, False, self.now))
            turn, has_doc, idle = t, float(hd), self.now - last
        i, n = self.pos.get(h, (0, 1))
        return np.array([best, math.log1p(turn), has_doc, math.log1p(idle), shared, live, (i + 1) / max(n, 1),
                         math.log1p(n), math.log1p(self.now - self.first_seen.get(h, self.now)),
                         math.log1p(self.uses.get(h, 0))], dtype=np.float64)


class LearnedAdmission(FeatureTracker):
    """Write on eviction iff the learned P(read again) >= threshold (plus ghost / prefix rules)."""

    name = "learned"

    def __init__(self, threshold: float, model: ContinuationModel, learned: LearnedModel,
                 prefix_consistent: bool = True, **kw):
        super().__init__(threshold, model, **kw)
        self.learned = learned
        self.prefix_consistent = prefix_consistent
        self.written: set[str] = set()
        self.dropped: set[str] = set()
        self.n_orphans = 0

    def score(self, h: str) -> float:
        if h in self.proven:
            return 1.0
        return self.learned.prob(self.features(h))

    def _orphan(self, h: str) -> bool:
        p = self.parent.get(h)
        return bool(self.prefix_consistent and p is not None and p in self.dropped and p not in self.written)

    def should_write(self, h):
        if self._orphan(h) and h not in self.proven:
            self.n_orphans += 1
            return False
        ok = self.score(h) >= self.threshold
        if ok:
            self.written.add(h)
            self.dropped.discard(h)
        return ok

    def on_drop(self, h):
        super().on_drop(h)
        self.dropped.add(h)

    def stats(self):
        return {**super().stats(), "orphans_skipped": self.n_orphans}


class BudgetAdmission(LearnedAdmission):
    """Endurance-budget controller: the admission threshold adapts so that the fraction of evicted
    blocks written to the SSD tracks `target` (e.g. 0.3 = at most ~30% of evictions). An integral
    controller on the running admit rate; the scorer ranks blocks, the controller sets how many."""

    name = "budget"

    def __init__(self, target: float, model, learned, gain: float = 0.02, **kw):
        super().__init__(0.5, model, learned, **kw)
        self.target, self.gain = target, gain
        self.n_seen = self.n_admit = 0

    def should_write(self, h):
        ok = super().should_write(h)
        self.n_seen += 1
        self.n_admit += int(ok)
        # integral control: admitting more than the target raises the bar, less lowers it
        self.threshold = min(0.99, max(0.01, self.threshold + self.gain * (int(ok) - self.target)))
        return ok

    def stats(self):
        return {**super().stats(), "budget_target": self.target, "final_threshold": self.threshold,
                "admit_rate": self.n_admit / max(1, self.n_seen)}


# --------------------------------------------------------------------------- training

def collect_examples(wl, block_tokens: int, ram_blocks: int, cont: ContinuationModel):
    """Replay a training workload through a block-granular RAM LRU (every evicted block is kept on
    the 'SSD', as with spill) and record (features, will-it-be-read-again) at every eviction."""
    from .runner import future_uses
    B = block_tokens
    future = future_uses(wl.requests, B)
    tr = FeatureTracker(0.5, cont)
    ram: OrderedDict[str, None] = OrderedDict()
    ssd: set[str] = set()
    X, y = [], []
    for r in wl.requests:
        hashes = block_hashes(r.prompt_ids, B)
        tr.observe_request(RequestContext(r.index, r.conv_id, r.turn, r.has_doc), hashes)

        def insert(h):
            ram[h] = None
            ram.move_to_end(h)
            while len(ram) > ram_blocks:
                eh, _ = ram.popitem(last=False)
                if eh in ssd:
                    continue
                X.append(tr.features(eh))
                y.append(int(any(u > r.index for u in future.get(eh, ()))))
                ssd.add(eh)
        n_hit = 0
        for h in hashes:                           # prefix lookup, SSD hits promoted to RAM
            if h in ram:
                ram.move_to_end(h)
            elif h in ssd:
                insert(h)
            else:
                break
            n_hit += 1
        if n_hit * B >= len(r.prompt_ids):
            n_hit -= 1
        for h in hashes[max(n_hit, 0):]:
            if h not in ram:
                insert(h)
    return np.array(X, dtype=np.float64).reshape(-1, len(FEATURES)), np.array(y, dtype=np.float64)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> LearnedModel:
    """L2-regularized logistic regression by Newton's method (IRLS) on standardized features."""
    mean = X.mean(0) if len(X) else np.zeros(X.shape[1])
    std = X.std(0) if len(X) else np.ones(X.shape[1])
    std[std < 1e-9] = 1.0
    Z = np.hstack([np.ones((len(X), 1)), (X - mean) / std])
    w = np.zeros(Z.shape[1])
    reg = l2 * np.eye(Z.shape[1])
    reg[0, 0] = 0.0                                  # bias not penalized
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -40, 40)))
        g = Z.T @ (p - y) + reg @ w
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -40, 40)))
    acc = float(((p >= 0.5) == (y > 0.5)).mean()) if len(y) else 0.0
    return LearnedModel(w, mean, std, n_train=len(y), pos_rate=float(y.mean()) if len(y) else 0.0, train_acc=acc)


def train_learned(train_wl, block_tokens: int, ram_blocks: int, cont: ContinuationModel) -> LearnedModel:
    X, y = collect_examples(train_wl, block_tokens, max(1, ram_blocks), cont)
    if len(y) == 0 or y.min() == y.max():            # degenerate training trace: fall back to the prior
        w = np.zeros(len(FEATURES) + 1)
        w[1] = 1.0
        mean, std = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
        mean[0] = 0.5
        return LearnedModel(w, mean, std, n_train=len(y), pos_rate=float(y.mean()) if len(y) else 0.0)
    return fit_logistic(X, y)
