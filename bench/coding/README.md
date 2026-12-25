# Coding tasks in Pi

Which model and reasoning level gives the best code on a Mac with 48 GB? Each run starts [Pi](https://github.com/earendil-works/pi) in a new project with one request. The agent reads, thinks, writes code and runs its own tests without help. Hidden tests then score the files that it leaves behind.

| Setup | Runs with every test passed | Average share of tests passed | Time for six tasks |
|---|---:|---:|---:|
| Glimmer 1.5, `low` | 4 of 12 | 78 % | 20 min |
| Glimmer 1.5, `medium` | 7 of 12 | 95 % | 44 min |
| Glimmer 1.5, `high` (one round) | 5 of 6 | 98 % | 74 min |
| Glimmer 1.5, `xhigh` | 9 of 12 | 94 % | 79 min |
| Qwen4-35B-A3B, `low` (one round) | 1 of 6 | 70 % | 79 min |
| Qwen4-35B-A3B, `high` | 5 of 12 | 89 % | 86 min |

`low` is good enough to fix described bugs and to extend code with clear rules. It fails on new code with difficult edge cases, and it reports such code as finished. The three higher levels are too close to rank with so few runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="timelines-dark.png">
  <img src="timelines-light.png" alt="Time that each setup spent on thinking, writing and running code, for each task">
</picture>

The bars show the first round. Total times are measured. The split between thinking, writing and running is estimated from the length of the logged text.

## Tasks

| Folder | Language | Request |
|---|---|---|
| [queue](tasks/queue) | JavaScript | Find the causes of five reported faults in a job queue |
| [refunds](tasks/refunds) | JavaScript | Add partial refunds to an order system and follow its `AGENTS.md` |
| [cron](tasks/cron) | Python | Find the next time of a schedule, also when clocks change |
| [intervals](tasks/intervals) | Rust | Write a map from ranges to values that splits and merges them |
| [mustache](tasks/mustache) | Swift | Write a template engine with exact rules for lines and errors |
| [sheet](tasks/sheet) | Python | Write a formula engine with errors, cycles and 20,000 linked cells |

Each folder has the starting point (`repo`), the hidden tests, and a reference solution that passes them.

## Conditions

- M4 Pro with 20 GPU cores and 48 GB, December 24 and 25, 2026. Each run had 20 minutes. The score counts what was in the project at that time.
- Glimmer: Q4_K weights in EmberKV Native with the draft model and greedy selection.
- Qwen4: Unsloth UD-Q4_K_XL in llama.cpp b13708 with MTP, on Metal, with the sampling settings that its authors recommend. It got the same short system prompt and tools as Glimmer.
- [runs.tsv](runs.tsv) has all runs. One Glimmer run lost its connection because of an engine fault, since fixed. It was repeated and does not count.

## Limits

- Six small projects with exact instructions do not show how a model handles large repositories, vague requests or design.
- Two rounds per setup leave much to chance. Glimmer `xhigh` passed everything in one round and three of six in the other. Qwen4 scored 9/9 and then 2/9 on the same task.
- The author of the tasks also worked on EmberKV. The hidden tests and the engine settings were not tuned to a result, but a check on `cron` that the request did not justify was corrected after it had cost both models a point. All runs were scored again.
- The time limit matters. Qwen4 at `xhigh` reached it in seven of nine runs, and an eighth reached an output limit of 32,768 tokens, so the table leaves this level out. Three of the later runs had a limit of 100,000 tokens. In the `queue` task, Qwen4 waited until the time limit for a test command that hung, at all levels. A person would have stopped it.
- Glimmer got caught in a loop in one `medium` run. The engine now [leaves such loops](../../native/src/loops.rs). These runs came before that change.

## Run it

```sh
bench/coding/run.py --check
bench/coding/run.py my-run medium
bench/coding/run.py my-run xhigh intervals sheet
```

This needs Pi, Node.js, Python 3.12 or later, Rust and Swift, and a server on port 8766 or at `BASE_URL`. The agent can run any command. Install Pi's sandbox extension or use a machine that you can afford to lose. The recorded runs used an earlier version of this script with the same prompts, limits and tests.
