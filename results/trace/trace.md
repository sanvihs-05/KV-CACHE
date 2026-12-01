# Admission policies on real chats (WildChat-1M) vs the synthetic workload

facebook/opt-1.3b, 256 MB RAM tier (bytes are facebook/opt-1.3b-equivalent; runs used facebook/opt-125m blocks with a RAM and SSD tiers of the same block capacity), sim engine with the real tokenizer (write / hit / recompute counts are engine-independent). WildChat: 3 disjoint slices of 120 English conversations; synthetic: 3 seeds of the default workload. Mean ± std over slices/seeds.


## wildchat (120 conversations, 315 requests per run)

| policy | SSD writes (GiB) | vs write-through | SSD hits | recomputed tokens | blocks dropped |
|---|---|---|---|---|---|
| no_ssd | 0.000 ± 0.000 | -100% | 0 | 194,053 | 2855 |
| write_through | 22.496 ± 7.680 | baseline | 957 | 132,826 | 0 |
| spill | 22.301 ± 7.623 | -1% | 957 | 132,826 | 0 |
| reuse | 10.883 ± 4.916 | -52% | 701 | 149,210 | 1198 |
| oracle | 5.996 ± 1.708 | -73% | 957 | 132,826 | 1391 |
| spill_int8 | 11.499 ± 3.931 | -49% | 957 | 132,826 | 0 |
| reuse_int8 | 5.612 ± 2.535 | -75% | 701 | 149,210 | 1198 |

## synthetic (20 conversations, 80 requests per run)

| policy | SSD writes (GiB) | vs write-through | SSD hits | recomputed tokens | blocks dropped |
|---|---|---|---|---|---|
| no_ssd | 0.000 ± 0.000 | -100% | 0 | 58,030 | 848 |
| write_through | 2.426 ± 0.593 | baseline | 662 | 15,662 | 0 |
| spill | 2.379 ± 0.568 | -2% | 662 | 15,662 | 0 |
| reuse | 1.793 ± 0.522 | -26% | 637 | 17,262 | 73 |
| oracle | 1.652 ± 0.551 | -32% | 662 | 15,662 | 62 |
| spill_int8 | 1.227 ± 0.293 | -49% | 662 | 15,662 | 0 |
| reuse_int8 | 0.925 ± 0.269 | -62% | 637 | 17,262 | 73 |
