# Speculative decoding on the M4 Pro

EmberKV Native, Meta Muse Glimmer 1.5 30B Q4_K with DFlash2, Apple M4 Pro with 48 GB of unified memory. 20 December 2026.

The target model can now accept several tokens on an alternate path in a single pass. On three job logs, the new tree reduced the number of verification passes from 108 to 102. The previous and new builds produced identical output token IDs on every paired request.

## Four pairs of runs

| Metric | [Previous build](https://github.com/mfunkie/emberkv/commit/1b77871ae86c85890f6fc89e65e85eb91010cdab) | New build | Change |
|---|---:|---:|---:|
| Output (tok/s) | 40.47 | 42.30 | +4.52% |
| Prefill (tok/s) | 137.79 | 137.72 | -0.05% |
| First model token (s) | 3.448 | 3.451 | +0.08% |
| Full request (s) | 6.588 | 6.489 | -1.50% |
| Verification passes per three jobs | 108 | 102 | -5.56% |
| Proposals accepted (%) | 36.99 | 40.09 | +3.09 pp |

The speed and time rows show medians across 12 job requests per build. Each server ran three 626-token jobs after a warmup. The jobs reused 149, 151 and 151 prompt tokens from memory. Each job produced 128 tokens. This limit includes internal tokens. The third job reached the limit without visible text on both builds. Prefill counts new prompt tokens only. Output speed excludes the first token. Full request time includes the local HTTP exchange and excludes server startup.

Each three-job set accepted 273 of 738 proposals before and 279 of 696 after. These totals include exact lookup. Each verification pass returns its accepted tokens and one more target prediction. For these fixed-length jobs, passes equal output tokens minus the first token and the accepted proposals. The acceptance change uses percentage points.

| Pair | First build | Extra requests | Previous output (tok/s) | New output (tok/s) | Matching IDs |
|---:|---|---|---:|---:|---:|
| 1 | Previous | Extended | [40.58](results/speculation/before1.json) | [43.03](results/speculation/after1.json) | 855 |
| 2 | Previous | Varied | [40.58](results/speculation/before2.json) | [41.59](results/speculation/after2.json) | 1,239 |
| 3 | New | Varied | [39.72](results/speculation/before3.json) | [43.02](results/speculation/after3.json) | 1,239 |
| 4 | New | Extended | [40.37](results/speculation/before4.json) | [40.79](results/speculation/after4.json) | 855 |

The order column shows which build ran first within each pair. Exploratory runs and tests took place between some of the measurements. Each server had a fresh disk cache. Both builds allocated 18,120,359,936 bytes of Metal memory at startup. Both used prepared weights, seven proposals, exact prompt lookup, FP16 KV and a 1,048,560-token context limit. These prompts did not fill the context window. The first three pairs used the selected scoring rule during development. The final pair used the release build after code cleanup and additional checks.

## Other requests

Each prompt ran twice per build with a 192-token limit. The speed columns give the median of those two runs. The pass counts apply to one request. The Rust and inventory prompts formed part of the initial experiments. The other four prompts tested the same rules on different tasks.

| Request | Previous output (tok/s) | New output (tok/s) | Change | Passes |
|---|---:|---:|---:|---:|
| Rust intervals | 38.93 | 41.40 | +6.4% | 55 → 50 |
| Inventory | 59.49 | 58.19 | -2.2% | 32 → 32 |
| TypeScript | 33.96 | 33.92 | -0.1% | 63 → 61 |
| Seasons | 36.89 | 38.74 | +5.0% | 58 → 53 |
| Python edit | 38.08 | 38.45 | +1.0% | 56 → 54 |
| JSON | 70.80 | 71.33 | +0.8% | 30 → 29 |

The gains depend on the prompt. Inventory already benefited from exact prompt lookup. Its pass count did not change. Small speed differences varied between runs. These measurements do not establish a speedup for every workload.

## How the tree works

1. The draft model supplies a shortlist of 16 candidates at each depth. The [Metal selector](src/selector.metal) uses a transition score that depends on the parent token.
2. The selector ranks each possible continuation by the probability of the whole path. It adds one node at a time until it fills seven slots. A high-probability alternative can have its own children. A single eight-row target pass checks the anchor and the seven proposals.
3. The [attention kernel](src/attention.metal) uses a route for each row. Each three-bit field gives the offset from a logical position to a physical cache row. The row sees the prefix, its own ancestors and itself. Siblings cannot affect one another.
4. The [Rust verifier](src/branches.rs) follows only exact target matches. It copies the selected rows in ascending order into the linear target and draft caches. The next prediction comes from the last accepted row. A linear batch uses zero routes.

The previous selector could add up to three alternate leaves. A leaf could rescue one token, then the next pass had to start. The new selector can spend all seven slots on one path or spread them across branches. The `alternate_proposals` counter now counts siblings after the first child of each parent. The `alternate_accepted` counter counts accepted siblings, including those deeper in a branch.

## Experiments and limits

An offline replay used the earlier output tokens and draft transition scores at 855 positions. It compared score scales, the weight of the standalone draft logit, depth preferences and estimates of future confidence. Each replay approximated the effect on the number of passes. The live runs determined the choice. On the three jobs a first tree with a 0.8 score scale needed 103 passes. The selected rule needed 102. It uses 0.75 times the standalone draft logit plus the transition score. A factor of 0.95 scales the sum before softmax. These constants affect only which proposals enter the tree.

The CPU and Metal selectors use the same rule and tie order. Floating-point reductions can change the proposal order for near ties. Only the target selects output tokens. Set `DRAFT_TREE=0` to use a linear draft. Positive widths other than seven also use a linear draft. The new kernels change the disk cache fingerprint. The server must create new snapshots after the upgrade.

## Verification

- The [paired results](results/speculation/summary.json) matched all 4,188 token IDs. Repeated prompts contribute to the total. Each benchmark request has a SHA-256 digest of its space-separated decimal token IDs.
- The [target alone](results/speculation/target.json) produced the same 855 tokens as the release build on the extended suite. Its three-job median output speed was 13.59 tok/s. This control disables the draft and prompt lookup.
- Both weight layouts passed 34 standard Rust tests and three model tests. The CPU tests covered all 5,040 parent assignments for seven ordered proposals. The model tests compared CPU and GPU choices and checked the cache across a ring wrap. The Metal tests covered branch descendants, local and global attention. The llama.cpp reference and the new build selected token 328.
- The [restart test](results/speculation/restart.json) restored 4,297 tokens from disk and returned `CEDAR`. In one [Pi test](results/speculation/pi.json), the first visible text took 12.638 s for a fresh greeting and 0.688 s for an exact repeat. Pi also read the package manifest through its file tool.

## Run the benchmark

Build the previous revision with `native/build.sh`. Save its binary as `target/native-prepared-before` in the new checkout. Stop any server on ports 8765 and 8766. Use the same model files. Run the commands from the repository root.

```sh
native/build.sh
.venv/bin/python native/bench.py --check-ids --extended prepared-before prepared
.venv/bin/python native/bench.py --check-ids --varied prepared-before prepared
.venv/bin/python native/bench.py --check-ids --varied prepared prepared-before
.venv/bin/python native/bench.py --check-ids --extended prepared prepared-target prepared-before
```

The [client](bench.py) compares complete token sequences within each command. Save the JSON results under `target/` after each command. The next command overwrites the files for each profile. Use synthetic prompts for this test. Server logs contain raw output token IDs.
