# kvwear: Measuring and Reducing the SSD Wear of KV-Cache Offloading on Consumer Hardware

*Draft report. All numbers come from the artifacts in `results/`; the section on each experiment names
its source file and the command that regenerates it.*

---

## Abstract

On-device LLM inference keeps the attention key–value (KV) cache of every conversation so that a
returning chat does not have to be recomputed. When GPU and host memory fill up, systems such as
FlexLLMGen and LMCache spill that cache to the SSD. Consumer SSDs, however, tolerate only a fixed
number of writes (their TBW rating), and no KV-offloading system measures or limits the endurance it
consumes. We present **kvwear**, a measurement framework and policy study for KV offloading on a
laptop (RTX 3050 4 GB, NVMe SSD). kvwear brackets every run with the drive's own SMART host-write
counter, subtracts background writes and a zero-KV control, and reports wear per token, per chat and
per year of the drive's rating. We find that off-the-shelf offloading writes 5.1 GB of KV per run,
that a write-through disk tier wastes up to 100% of its writes when the working set fits in RAM, and
that the WSL2 virtual disk amplifies writes by 1.4–2.0× beyond what the operating system reports.

We treat KV-to-SSD admission as a flash-cache admission problem and combine two orthogonal levers:
a **reuse-aware admission filter** that writes an evicted KV block only if its conversation is
predicted to return, and **int8 quantization** of the blocks that are written. Together they cut SSD
writes by **64–76%** on OPT-1.3B with no measurable latency cost and 99.0% top-1 agreement with the
exact cache, by 52–62% on Qwen2.5-0.5B, and by **75% on 360 real ChatGPT conversations
(WildChat-1M)**. On real chats the original Bayesian predictor loses 23–27% of the SSD reloads that a
perfect (oracle) policy keeps; a **logistic-regression admission model trained to imitate the oracle**
keeps 5–11 percentage points more reloads at the same write volume, and an **endurance-budget
controller** makes the write volume predictable (±2–4% across trace slices instead of ±12%).
Finally, a hand-written CUDA data path keeps compression off the critical path: quantization kernels
reach 94% of DRAM bandwidth and are bit-identical to the CPU codec, cached blocks reload 8–25× faster,
and an attention kernel that reads the on-SSD int8 format directly (on the tensor cores for
grouped-query models) is up to 13× faster than PyTorch's SDPA and makes long-context decoding 2.18×
faster with half the KV memory.

---

## 1. Introduction

The KV cache is the working memory of a transformer during generation: for each previous token, each
layer stores a key and a value vector. For OPT-1.3B in fp16 this is 192 KiB per token, so a
2,000-token conversation holds 375 MiB of KV. A 4 GB laptop GPU cannot keep many conversations
resident, so offloading systems move KV to host RAM and then to the SSD, and reload it when the
conversation continues. Reloading is cheaper than recomputing the prompt, which is the reason KV is
kept at all.

Every byte written to an SSD consumes endurance, whether or not it is ever read back. A consumer
512 GB drive is typically rated around 300 TBW. KV offloading writes in large, regular volumes, and in
multi-turn chat a large share of the KV that is saved is never read again:

* the last turn of every conversation has no successor;
* many users abandon a conversation after one or two turns;
* when a long history is truncated, every later block gets a new prefix hash, so the old blocks
  become unreachable;
* one-off content (a pasted error log) appears in a single turn.

Existing KV-offloading systems optimize throughput, hit rate and time-to-first-token (TTFT) and
treat the SSD as an infinitely rewritable tier. This report asks two questions:

1. **How much does KV-cache offloading actually wear a consumer SSD?**
2. **How many of those writes are unnecessary, and can a smarter tier avoid them without slowing
   inference down?**

**Contributions.**

1. *Endurance as a first-class metric.* A measurement methodology that brackets every run with the
   drive's SMART counter, subtracts measured background writes and a zero-KV control, and exposes
   two systematic effects that invalidate naive measurements: virtual-disk write amplification
   (1.4–2.0×) and page-cache absorption of short-lived KV files (§5).
2. *KV admission as flash-cache admission.* A reuse-aware admission filter with structural signals
   that exist only for KV (prefix sharing across conversations, blocks made unreachable by
   truncation) and a Bayesian continuation model (§4.3), evaluated together with int8/int4
   quantization against write-through, write-back, a no-SSD lower bound and a future-knowing oracle.
3. *A learned admission policy and an endurance-budget controller* (§4.4–4.5): logistic regression
   trained on the oracle's own decisions, a prefix-consistency rule, and an integral controller
   that adapts the threshold to a write budget.
4. *Evaluation on real conversations* (WildChat-1M) in addition to a parameterized synthetic
   workload, made practical by an exact fast simulator that reuses the store and policy code (§5.4).
5. *A GPU data path for compressed KV* (§7): bit-exact quantization kernels at the bandwidth limit,
   a single-launch reload path, stream-overlapped encoding, paged int8 decode attention
   (flash-decoding; tensor cores for GQA), and a closed int8 loop from SSD to attention and back.

---

## 2. Background

**KV size.** For a model with L layers, H_kv key–value heads and head dimension d, in fp16:

```
bytes per token = L × 2 × H_kv × d × 2
OPT-1.3B      : 24 × 2 × 32 × 64 × 2 = 196,608 B (192 KiB)
Qwen2.5-0.5B  : 24 × 2 ×  2 × 64 × 2 =  12,288 B ( 12 KiB, grouped-query attention, 7 query heads per KV head)
```

**Blocks and prefix hashing.** kvwear stores KV in blocks of 64 tokens (12 MiB for OPT-1.3B). As in
vLLM and LMCache, a block's identity is a hash chained over its tokens and all previous blocks, so
identical prefixes (a shared system prompt, a document pasted by several users) map to the same
blocks, and a lookup returns the longest run of leading blocks that are available.

**SSD endurance.** NVMe drives report *Data Units Written* (host writes, 512,000-byte units) in SMART.
The rated endurance (TBW) bounds the total host writes over the warranty. SMART counts host writes,
not NAND writes, so internal write amplification comes on top: every wear figure in this report is
a lower bound.

---

## 3. Related work

*KV-cache offloading.* FlexGen/FlexLLMGen (Sheng et al., ICML 2023) offloads weights and KV across
GPU, CPU and disk for batch inference; its 4-bit group-wise cache compression is the reference for
kvwear's int4 codec. vLLM/PagedAttention (Kwon et al., SOSP 2023) introduced block-granular KV
management. LMCache provides a GPU→CPU→disk KV store with prefix-chained hashing and a write-through
disk tier (kvwear's `write_through` baseline). CachedAttention/AttentionStore (Gao et al., USENIX ATC
2024) keeps multi-turn KV in a hierarchical cache; Mooncake (FAST 2025) disaggregates the KV store;
SGLang's RadixAttention reuses prefixes across requests. These systems optimize hit rate, throughput
and TTFT; none models or limits SSD endurance.

*KV quantization.* KIVI (Liu et al., ICML 2024) and KVQuant (Hooper et al., NeurIPS 2024) quantize
KV to 2–4 bits. kvwear uses simple group-wise int8/int4 and measures the quality cost directly,
because the goal is the write reduction rather than a new quantizer.

*Flash-cache admission.* Flashield (Eisenman et al., NSDI 2019) filters writes to flash with a
learned DRAM-resident classifier to limit wear; RIPQ (FAST 2015), Kangaroo (SOSP 2021) and CacheLib
(OSDI 2020) design flash caches around write patterns and endurance. Learning-based cache policies
that imitate an offline optimum (e.g. learning relaxed Belady for CDN caches) motivate the learned
admission model of §4.4. kvwear transfers this line of work to KV blocks.

*Attention kernels.* FlashAttention-2 and flash-decoding (split-K over the sequence for single-token
queries) inform the decode kernels of §7.

---

## 4. System design

### 4.1 Tiered store

`TieredKVStore` (`kvwear/store.py`) keeps blocks in a RAM tier (LRU by bytes) backed by an SSD tier
(LRU by capacity, one file per block, asynchronous writer thread with back-pressure). A request looks
up its prompt's block hashes in order; RAM hits are promoted, SSD hits are read and inserted into RAM,
and the first miss ends the usable prefix. The uncached suffix is recomputed and its new blocks are
offered to the store. A **policy** is an admission rule plus a codec.

![Figure 1: kvwear architecture](figures/fig1_architecture.png)

**Figure 1.** Data flow. New KV blocks enter the RAM tier; when RAM evicts a block the admission
policy decides whether it is written to the SSD (optionally quantized) or dropped. A dropped block
that is needed again is recomputed.

### 4.2 Baseline admission rules

| Rule | Behaviour |
|---|---|
| `always` (write-through) | write every new block when it is created (LMCache-style disk tier) |
| `evict` (spill, write-back) | write a block when RAM evicts it |
| `none` (no SSD) | never write; a miss recomputes |
| `oracle` | write an evicted block iff the future trace looks it up again (not implementable; the bound for admission) |

### 4.3 Reuse-aware admission (Bayesian)

When RAM evicts a block, `ReuseAware` (`kvwear/policy.py`) scores it, in order:

| Condition | Score |
|---|---|
| proven: dropped earlier, then requested again (ghost list) | 1 |
| shared: in the prompts of ≥ 2 conversations | 1 |
| dead: no live conversation's current context contains it | 0 |
| otherwise | max over owning conversations of P(return) |

and writes it iff the score ≥ 0.5. P(return) comes from a continuation model fitted on a training
trace that is disjoint from the evaluated one:

```
p_cont(t, doc) = (continued(t, doc) + 1) / (reached(t, doc) + 2)        Laplace-smoothed: P(turn t is not the last)
S(g)           = P(gap between two turns of a conversation > g)        empirical survival function of idle time
P(return | g)  = p·S(g) / (p·S(g) + (1 − p))                            Bayes' rule, p = p_cont(t, doc)
```

Idle time g is measured in requests (on a device it would be wall-clock time since the user's last
message). The model gives every block of a conversation the same score.

### 4.4 Learned admission

The Bayesian model predicts *whether the conversation returns*; what matters is *whether the block
is read again*. `LearnedAdmission` (`kvwear/learned.py`) learns the latter directly:

* **Label.** y = 1 iff the evicted block is looked up again later: exactly the oracle's rule.
* **Features** (available online at eviction time): the Bayesian estimate itself, turn index,
  pasted-document flag, idle time, shared flag, live flag, relative position of the block in its
  prompt, prompt length in blocks, block age and number of past requests for the block (log-scaled
  where unbounded).
* **Training data.** The training trace is replayed through a block-granular RAM LRU of the
  evaluated capacity; every eviction yields one (features, label) example.
* **Model.** L2-regularized logistic regression on standardized features, fitted by Newton's method
  (IRLS). Inference is one dot product per eviction.
* **Deterministic rules.** The ghost list is kept, and a *prefix-consistency* rule skips any block
  whose predecessor was dropped and never written: prefix lookups stop at the first missing block,
  so such a block can never be reloaded.

### 4.5 Endurance-budget controller

`BudgetAdmission` keeps the learned scorer but replaces the fixed threshold with an integral
controller on the admit rate: after every decision the threshold moves by `gain × (admitted − target)`,
so the fraction of evicted blocks written converges to `target`. The target can be derived from an
endurance budget (TBW per year divided by the expected eviction volume). The predictor ranks blocks;
the controller decides how many are written.

### 4.6 Codecs

Blocks are quantized along head_dim in groups of 64 values: int8 stores one fp16 absmax/127 scale
per group (0.52× of fp16); int4 stores an fp16 scale and minimum per group and two values per byte
(0.28×). An optional zstd pass is available. Every block carries a small header.

---

## 5. Methodology

### 5.1 Platform

RTX 3050 Laptop GPU (Ampere, 4 GB, 188 GB/s), Samsung PM9A1 512 GB NVMe (rating assumed 300 TBW),
Windows 11 with WSL2 Ubuntu 22.04 (the virtual disk lives on the measured SSD), torch 2.5.1,
transformers 4.51.3. Models: OPT-1.3B and Qwen2.5-0.5B-Instruct in fp16.

### 5.2 Workloads

*Synthetic.* 20 multi-turn chats with 4 open at once; a mix of document Q&A (700–1,000-token
documents shared across users), debugging (one-off error logs) and general chat; per-kind turn
counts; a 2,000-token context with oldest-turn truncation. Variants: 1,000-token context; Qwen with
the same token capacity; Qwen with 8–12K-token documents and a 16K context.

*Real (WildChat-1M).* 5,000 English, non-toxic multi-turn ChatGPT conversations (ODC-BY), with real
content and turn structure, interleaved like the synthetic workload. Conversations average 2.8 turns;
49% have a single turn and 17% have five or more. The predictors train on the conversations that
follow each evaluated slice.

![Figure 2: WildChat workload](figures/fig_wildchat.png)

**Figure 2.** The WildChat sample. Half of all conversations end after one turn, so any KV written
for them is never read again; user messages are short (median 15 words) but have a long tail of
pasted documents and code.

### 5.3 Measurement protocol

Per repetition, policies run in shuffled order; each run is bracketed by SMART reads with a Linux
`sync`, a Windows volume flush and a 20 s settle. Idle windows before and after each stage give a
background write rate (~1.4 GB/h) that is subtracted. A `no_ssd` control (which writes no KV but
still causes ~1.2 GB of SMART writes from paging) is subtracted to obtain KV-attributable wear.
Policy comparisons use the Linux block-device counter (±0.1%); SMART (±0.5–1 GB per run) is the
ground truth for absolute wear. Three repetitions per policy.

### 5.4 Exact fast simulation

Admission, hits and SSD write counts depend only on block hashes, block geometry and tier capacities,
never on KV values. `kvwear/fastsim.py` drives the *same* `TieredKVStore` and policy objects with
placeholder blocks and an in-memory SSD index whose sizes are the codec's exact encoded sizes. A test
(`tests/test_fastsim.py`) checks that it reproduces the file-writing runner's counts exactly for ten
policies (hits, misses, admissions, writes, bytes, recomputed tokens). It makes the threshold sweeps
of §6.5 (10 trace slices × 25 policies) take minutes instead of days, on the real OPT-1.3B geometry
without writing anything to the laptop's SSD.

---

## 6. Results

### 6.1 Off-the-shelf offloading

FlexLLMGen with the KV cache 100% on disk (1,024-token prompts, 128 generated tokens, batch 4×4)
writes **5.1 ± 0.8 GB** of KV-attributable SMART writes per run (3.63 GB by the Linux counter). Its
4-bit cache compression reduces this to 2.4 ± 0.8 GB (Linux: −71%) at the same decode speed
(10.1 vs 10.2 tok/s). Within a single generation every block written is re-read at every decode
step, so admission cannot help there: savings exist only *across* requests, which is why kvwear
evaluates multi-turn chat.

### 6.2 Main result: OPT-1.3B, 256 MB RAM tier

*Source: `results/final/report_ram256_linux/summary.csv`.* Linux counter, mean latency per turn,
3 repetitions.

| Policy | Writes saved | Latency Δ | TTFT Δ |
|---|---|---|---|
| spill | 2% | −1% | −4% |
| reuse | 30% | −4% | −12% |
| oracle (admission bound) | 40% | −4% | −14% |
| spill_int8 | 49% | −2% | −10% |
| **reuse_int8** | **64%** | **−3% (±5)** | −13% |
| spill_int4 | 72% | +1% | +4% |
| reuse_int4 | 80% | −1% | −5% |
| no_ssd | 100% | +8% | −14% |

Admission and quantization compound: 30% (admission) and 49% (int8) give 64% together. No latency
difference is resolved beyond the ±5% run-to-run noise. Write-through writes 0.100 GB per chat
(Linux); the SSD absorbs **2.0×** that (SMART ÷ Linux), the virtual-disk amplification.

![Figure 3: writes saved vs latency](../results/final/report_ram256_linux/tradeoff.png)

**Figure 3.** SSD writes saved vs change in mean latency per turn (OPT-1.3B, 256 MB RAM tier; error
bars = 1 std over 3 repetitions). Every SSD policy lies within the run-to-run noise of write-through;
only `no_ssd`, which recomputes every miss, is measurably slower.

![Figure 4: writes per policy](../results/final/report_ram256_linux/writes_per_policy.png)

**Figure 4.** GB written to the SSD per 1,000 prompt tokens for each policy (same setting).

### 6.3 Other settings

| Setting (Linux counter) | reuse | reuse_int8 | oracle | no_ssd latency |
|---|---|---|---|---|
| OPT-1.3B, 1,000-token context | 54% | **76%** | 82% | +1% |
| OPT-1.3B, 1 GB RAM tier | 99.7–99.8% | 99.8% | – | – |
| Qwen2.5-0.5B, short chats | 26% | **62%** | 37% | −1% |
| Qwen2.5-0.5B, 8–12K-token documents | 7% | **52%** | 21% | **+43%** |

* With aggressive truncation (1,000-token context) far more KV is dead on arrival; baseline writes
  triple and admission alone saves 54%.
* With a 1 GB RAM tier the working set fits in RAM, the SSD is never read, and write-through still
  writes 0.10 GB per chat: **100% wasted endurance**.
* The relative savings transfer to a GQA model, while absolute wear per chat is ~14× lower
  (12 vs 192 KiB/token).
* With long documents, recomputing (no SSD) is 43% slower than reloading (TTFT 0.83 s vs 0.21 s):
  the SSD tier pays for itself, and int8 is where the savings come from (most long-document blocks
  are shared and worth keeping).

![Figure 5: savings by setting](figures/fig_savings_by_setting.png)

**Figure 5.** Write savings of reuse-aware admission, int8 alone and both together in every setting,
with the oracle admission bound (orange tick, fp16). The two techniques compound everywhere; the
1,000-token and long-document settings were not run with `spill_int8`.

![Figure 6: long-document trade-off](../results/final/report_qwen_long_linux_bytes_written/tradeoff.png)

**Figure 6.** The long-document setting (Qwen2.5-0.5B, 8–12K-token documents): dropping the SSD tier
costs +43% latency, so the tier must stay and the savings must come from what it writes.

### 6.4 Quality of quantized KV

*Source: `results/prelim/quality_opt-1.3b.json` (OPT-1.3B, 20 samples).*

| Codec | Top-1 agreement with fp16 | KL divergence | Perplexity |
|---|---|---|---|
| int8 | **99.0%** | 0.00026 | +0.05% |
| int4 | 81.6% | 0.072 | +2.5% |

int8 is effectively free; int4 saves more writes but changes the model's predictions.

### 6.5 Real conversations and the admission predictor

*Source: `results/trace/trace.md` (3 slices, file-writing sim engine) and
`results/predictor/predictor.md` (10 slices, exact fast simulation; OPT-1.3B geometry, 256 MB RAM,
20 GB SSD).*

**Savings on real chats.** On WildChat, write-through writes 22.5 ± 7.7 GiB per 120 conversations;
`reuse` saves 52% (vs 26% on synthetic chats), `spill_int8` 49%, and `reuse_int8` **75%** (vs 62%).
Real conversations end early far more often, so more of what write-through persists is dead.

**The predictor's cost.** The Bayesian policy loses 23% of the SSD reloads the oracle keeps on real
chats (77% kept at the default threshold), against 4% on synthetic chats, and recomputes 11.7% more
prompt tokens. The oracle saves 72% of writes with no lost reloads, so better prediction has room.

**Learned vs Bayesian at equal write volume** (SSD reloads kept, % of the oracle's; interpolated
along each policy's threshold sweep, mean of 10 slices):

| SSD writes (% of write-through) | Bayesian | Learned | Difference |
|---|---|---|---|
| 30% | 55% | 61% | +6 pts |
| 40% | 64% | 75% | **+11 pts** |
| 50% | 75% | 84% | +9 pts |
| 60% | 85% | 90% | +5 pts |

On real chats the learned policy dominates the Bayesian one across the whole trade-off curve. On the
synthetic workload, whose generator matches the Bayesian model's assumptions, the two are equal
(95% of reloads at 70% of the writes for both).

![Figure 7: admission trade-off](../results/predictor/pareto.png)

**Figure 7.** SSD hits kept (% of the oracle's) vs SSD writes (% of write-through) as each
policy's threshold sweeps from 0.1 to 0.9, mean of 10 slices. Squares: the budget controller at
targets of 20–50%; star: oracle; diamond: spill / write-through; open circles: the default threshold
0.5. Left: WildChat, where the learned curve lies above the Bayesian one. Right: synthetic chats,
where the two coincide.

**What the learned model uses.** Standardized logistic-regression weights on WildChat (log-odds per
+1 standard deviation): *live* (the block is still inside some conversation's context) +1.50, the
Bayesian estimate +1.06, prompt length −0.91 (long prompts are truncated, so their blocks die), idle
time +0.50, past requests for the block +0.48, block age −0.33; turn index, document and sharing flags
carry little weight once the others are known. The model reaches 80% training accuracy on a 23%
positive rate (2,065 training evictions per slice).

![Figure 8: learned model weights](figures/fig_learned_weights.png)

**Figure 8.** Standardized weights of the learned admission model on WildChat. Whether the block is
still inside a live context matters more than the Bayesian continuation estimate, and long prompts
argue against writing (truncation will discard their blocks).

**Calibration.** At the default threshold 0.5 the learned policy is more conservative than the
Bayesian one (−71% writes with 61% of reloads vs −48% with 77%), because its probabilities are
calibrated to a 23% base rate. The operating point should be chosen on the curve, or by budget:

**Endurance budget.** With the controller, the write volume follows the target and becomes
predictable across slices:

| Policy | Writes (% of write-through) | Reloads kept | Spread of writes across slices |
|---|---|---|---|
| Bayesian, t = 0.5 | 52.0% | 77.0% | ± 11.7 |
| learned + budget 40% | 41.3% | 74.5% | ± 3.4 |
| learned + budget 50% | 47.3% | 78.4% | ± 4.2 |

A budget of 50% admits fewer blocks than the Bayesian policy and keeps slightly more reloads, with a
write volume three times more predictable, which is what an endurance guarantee needs.

![Figure 9: budget controller](figures/fig_budget.png)

**Figure 9.** Per-slice write volume (left) and reloads kept (right) on the 10 WildChat slices. With
a fixed threshold the write volume of the Bayesian policy ranges from 33% to 72% of write-through;
the budget controller holds it near its target.

### 6.6 Distribution shift

Training the Bayesian predictor on a deliberately different workload (80% general chats, 1–3 turns,
8 shared documents) makes it more conservative: 17% fewer writes, 15% fewer SSD hits, 27% more
recomputation, with writes per useful hit unchanged (3.5 vs 3.6 MB). It moves along the trade-off
curve rather than collapsing, because the structural signals (ghost, shared, dead) do not depend on
the learned statistics.

### 6.7 What it means for a drive

From the measured GB per chat (OPT-1.3B, 256 MB RAM tier, Linux counter), at 300 chats/day on a
300 TBW drive: write-through consumes 3.6% of the rating per year (27.5 years to the rating from KV
alone), `reuse_int8` 1.3% per year (76 years). Including the measured virtual-disk amplification
(×2.0) halves both lifetimes. For Qwen-class models (12 KiB/token) the wear is about 14× lower. The
dashboard's lifetime calculator recomputes these projections for any usage level.

![Figure 10: projected SSD lifetime](figures/fig_lifetime.png)

**Figure 10.** Years until the drive's 300 TBW rating from KV writes alone at 300 chats/day, without
(solid) and with (hatched) the measured virtual-disk amplification. Lifetime scales inversely with
usage: at 3,000 chats/day, divide every bar by 10 and write-through with amplification falls below a
5-year warranty.

---

## 7. GPU data path

The CPU codec and loader put compression on the critical path. kvwear's CUDA path (`kvwear/cuda/`,
details in `docs/CUDA.md`) keeps the on-SSD byte format and every admission decision unchanged.

| Component | Result (RTX 3050 Laptop) |
|---|---|
| Quantization kernel, five optimization stages (naive → warp shuffles → half2 → register cache → sub-warp 128-bit I/O) | 7.7 → **177 GB/s** int8 (94% of the 188 GB/s peak; 23× naive, 16× the same math in PyTorch); output bit-identical to the CPU codec (`--fmad=false`, IEEE division, round-half-even) |
| Reload path: all cached blocks in one pinned buffer, pipelined DMA, one dequantize-and-scatter launch | 8.4× (fp16), 14× (int8), **25×** (int4) faster than CPU decode + concatenate + copy |
| Encoding on the SSD writer's own CUDA stream with pinned buffers | +2% model time, vs +49% blocking and +133% (late completion) on a CPU thread |
| Paged int8 decode attention (flash-decoding, reads the SSD's int8 blocks via a block table) | MHA (OPT-1.3B, 32K tokens): 1.95× the same algorithm on fp16, 4× PyTorch SDPA, 92% of DRAM bandwidth |
| GQA on the tensor cores (v4 WMMA; v5 register-resident `mma.sync` PTX, FlashAttention-2 style) | 2.3–2.4× the best CUDA-core kernel, **9–13× PyTorch SDPA** at 32K; 82% of the measured bandwidth ceiling at 17–25% occupancy |
| int8 GPU KV cache in HF generation (Qwen2.5-0.5B) | **2.18× faster decode** at 31.7K tokens, KV memory 373 → 192 MB, 95–100% next-token agreement |
| End to end with the real model (CPU vs CUDA codec) | TTFT −47% to −60% for quantized policies on OPT-1.3B, identical SSD bytes |
| Closed int8 loop (`store.gpu_kv=int8`) | SSD int8 → GPU int8 cache by a repack kernel → int8 attention → finished int8 blocks back to the store; exported blocks byte-identical to the CPU codec, identical admission and SSD bytes (tests); end-to-end timing pending |

A measured roofline (FMA-chain and 128-bit streaming kernels: 4.85 TFLOP/s, 170 GB/s) and the
per-kernel occupancy report located the remaining bottleneck: the CUDA-core GQA kernel needed 168
registers per thread (25% occupancy) and reached only 18% of the bandwidth, which motivated the
tensor-core redesign.

![Figure 11: quantization kernel ladder](../results/cuda/kernel_bandwidth.png)

**Figure 11.** Achieved bandwidth of each optimization stage of the quantization kernel on 192 MiB
of OPT-1.3B KV, against the device-to-device memcpy ceiling and the 188 GB/s DRAM peak.

![Figure 12: reload path](../results/cuda/assembly_speedup.png)

**Figure 12.** Time to load 16 cached blocks (1,024 tokens) into the attention cache: CPU decode,
concatenate and copy vs the CUDA block loader.

![Figure 13: stream overlap](../results/cuda/overlap_timeline.png)

**Figure 13.** GPU timelines (CUDA events) of six prefills with KV encoding: blocking on the
default stream, on a CPU thread, and on the SSD writer's own CUDA stream, where encoding hides
under the model's kernels.

![Figure 14: roofline](../results/cuda/roofline.png)

**Figure 14.** Left: measured roofline of the RTX 3050 Laptop GPU (170 GB/s, 4.85 TFLOP/s) with
each kernel version placed by arithmetic intensity; cuBLAS GEMMs mark the compute-bound region.
Right: bandwidth efficiency of the memory-bound kernels, as a percentage of the measured DRAM ceiling.

![Figure 15: occupancy](../results/cuda/occupancy.png)

**Figure 15.** Theoretical occupancy of every kernel and the resource that limits it (registers per
thread in the labels). The CUDA-core GQA kernel for Qwen2.5-0.5B needs 168 registers and is limited
to 25%.

![Figure 16: decode attention](../results/cuda/attention_decode.png)

**Figure 16.** Decode-attention time per layer vs context length for the three model shapes:
PyTorch SDPA, the dense fp16 kernel, dequantize-then-SDPA, and the paged int8 kernels v1–v5 (log
scales).

![Figure 17: generation with int8 GPU cache](../results/cuda/generate.png)

**Figure 17.** Decode throughput and KV memory of Qwen2.5-0.5B generation with the fp16 vs int8 GPU
KV cache as the context grows to 31.7K tokens.

---

## 8. Discussion and limitations

* **Host vs NAND writes.** SMART counts host writes; internal SSD write amplification adds to them.
  All wear figures are lower bounds.
* **Virtualization.** The WSL2 virtual disk amplifies writes 1.4–2.0×; native Linux would write less
  for the same KV. The policy comparison uses the in-VM Linux counter and is unaffected.
* **Workloads.** The main SMART campaign uses the synthetic generator. The real-chat results are
  write counts (exact simulation, not SMART), and the interleaving of real conversations is
  synthetic (WildChat timestamps would allow real arrival order).
* **Repetitions.** Three repetitions resolve write reductions tightly (±0.1%) but not small latency
  differences (±5–21%); latency claims are limited to "no measurable cost".
* **Models.** Small models fit the 4 GB GPU. Larger models have more KV per token and higher
  recompute cost, which should favour offloading, but this is untested here.
* **Predictor.** The learned model is a linear classifier with ten features. On real chats it still
  keeps only 61–90% of the oracle's reloads depending on the operating point; richer features
  (message lengths, wall-clock idle time) or a sequence model may close more of the gap.
* **Oracle.** The oracle bounds admission in fp16, so quantized policies can exceed it in bytes.

---

## 9. Conclusion

KV-cache offloading can consume consumer-SSD endurance at a rate no current system accounts for, and
much of what it writes is never read back. Treating KV-to-SSD admission as a flash-cache admission
problem, and combining it with int8 quantization, removes 64–76% of the writes on OPT-1.3B and 75% on
real conversations, with no measurable latency cost and 99% next-token agreement. A learned admission
policy that imitates the oracle keeps up to 11 points more reloads than a Bayesian continuation model
at the same write volume on real chats, and an endurance-budget controller turns the write volume
into a predictable quantity. A CUDA data path makes the compressed representation faster than the
uncompressed one, from the SSD all the way to the attention kernel.

---

## Appendix A: Reproducing the results

```bash
# measurement campaign (Windows, elevated, plugged in)
powershell -ExecutionPolicy Bypass -File windows\run_all.ps1
# real conversations
python tools/prep_wildchat.py --out ~/traces/wildchat_en.jsonl --limit 5000
python -m kvwear.trace_experiment --trace ~/traces/wildchat_en.jsonl --out results/trace
# admission predictor: Bayesian vs learned vs oracle, threshold sweeps, budget controller
python -m kvwear.predictor_experiment --trace ~/traces/wildchat_en.jsonl --out results/predictor
# paper figures drawn from the recorded results (docs/figures/)
python tools/make_paper_figures.py --trace ~/traces/wildchat_en.jsonl
# GPU benchmarks
bash linux/cuda_env.sh python -m kvwear.cuda.bench --out results/cuda
bash linux/cuda_env.sh python -m kvwear.cuda.bench_attention --out results/cuda
bash linux/cuda_env.sh python -m kvwear.cuda.bench_generate --out results/cuda
bash linux/gpu_loop_e2e.sh                      # closed int8 loop, end to end
# tests (193 in WSL with the GPU)
bash linux/cuda_env.sh python -m pytest -q tests
# dashboard
bash linux/dashboard.sh                         # http://localhost:8765
```

## Appendix B: Figure files

All figures are PNGs at print resolution. Figures 1, 2, 5, 8, 9 and 10 are drawn from the recorded
results by `python tools/make_paper_figures.py`; the others are written by the experiment and
benchmark scripts themselves.

| # | Figure | Section | File |
|---|---|---|---|
| 1 | Architecture and data flow | 4.1 | `docs/figures/fig1_architecture.png` |
| 2 | WildChat workload: turns and message lengths | 5.2 | `docs/figures/fig_wildchat.png` |
| 3 | Writes saved vs latency, OPT-1.3B 256 MB | 6.2 | `results/final/report_ram256_linux/tradeoff.png` |
| 4 | Writes per policy, OPT-1.3B 256 MB | 6.2 | `results/final/report_ram256_linux/writes_per_policy.png` |
| 5 | Write savings in every setting | 6.3 | `docs/figures/fig_savings_by_setting.png` |
| 6 | Long-document trade-off, Qwen2.5-0.5B | 6.3 | `results/final/report_qwen_long_linux_bytes_written/tradeoff.png` |
| 7 | Admission trade-off: Bayesian vs learned vs budget vs oracle | 6.5 | `results/predictor/pareto.png` |
| 8 | Learned model weights | 6.5 | `docs/figures/fig_learned_weights.png` |
| 9 | Budget controller: per-slice writes and reloads | 6.5 | `docs/figures/fig_budget.png` |
| 10 | Projected SSD lifetime | 6.7 | `docs/figures/fig_lifetime.png` |
| 11 | Quantization kernel ladder | 7 | `results/cuda/kernel_bandwidth.png` |
| 12 | Reload path: CPU vs CUDA loader | 7 | `results/cuda/assembly_speedup.png` |
| 13 | Stream overlap timeline | 7 | `results/cuda/overlap_timeline.png` |
| 14 | Roofline and bandwidth efficiency | 7 | `results/cuda/roofline.png` |
| 15 | Kernel occupancy | 7 | `results/cuda/occupancy.png` |
| 16 | Decode attention v1–v5 vs context | 7 | `results/cuda/attention_decode.png` |
| 17 | Generation with the int8 GPU cache | 7 | `results/cuda/generate.png` |
