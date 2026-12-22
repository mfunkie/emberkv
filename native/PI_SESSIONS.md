# Pi sessions on the M4 Pro

EmberKV Native, Meta Muse Glimmer 1.5 30B Q4_K with DFlash2, Apple M4 Pro (20 GPU cores) with 48 GB of unified memory. 22 December 2026.

This round measures a short scripted Pi session instead of single prompts. Two of its six prompts failed before, even after Pi retried them. Both now work, and a saved chat resumes in 1 second instead of 25.

| Time to the first token (s) | Before | After |
|---|---:|---:|
| First message, nothing cached | 15.2 | 15.8 |
| First message in another project | failed | 9.5 and 9.8 |
| New chat in a known project | 0.3 | 0.4 |
| Next message in a chat | 0.88 | 0.22 |
| Chat resumed after a server restart | 24.7 | 1.0 |

Each build ran the session once, except that an earlier version of the new build ran it too, with similar times. The model chose different steps in the two builds, so compare matching rows, not totals. The logs list every request [before](results/pi-sessions/before.txt) and [after](results/pi-sessions/after.txt). Decoding speed did not change: 56.0 tok/s before and 56.1 after, in four alternating runs each. Two prompts without tools gave identical text.

## Changes

- **Tool names.** Glimmer sometimes calls `bash.bash` instead of `bash`. The server rejected that with an HTTP 500 error, and so did earlier builds. It now follows the rule in Meta's parser.
- **Tool definitions.** The prompt listed JSON keys in alphabetical order without spaces. It now matches Meta's template byte for byte. Four recorded Pi conversations were compared. Replies to requests with tools can therefore differ from earlier builds. The first message has about 80 more tokens.
- **Reasoning and progress text.** The server used to drop both. It now returns them as `reasoning_content` and `content`, like Meta's server. Pi sends them back, so the next prompt repeats the generated tokens and the server does not evaluate them again. Pi shows this text.
- **Shared prefixes.** System prompts have their own places on disk, by last use. Chats can no longer displace them. A new project can reuse the prompt up to its working directory. Prefixes above 3,072 tokens require a full match.
- **Chats.** The server keeps the last four chats, one snapshot each. It writes a chat after a 3-second pause or before another chat replaces it in memory. It no longer writes during a chain of tool calls.
- **Date change.** Pi's prompt contains the date, so each new day used to start from zero. After 10 idle minutes, the server now evaluates the last system prompt again with the new date. This takes about 15 s of GPU time per day. A request interrupts it within about 1 s.

## Project folder

Pi ends its system prompt with the project folder, and the tool definitions follow it. A new project could therefore reuse only 870 of about 2,130 tokens. The [Pi extension](../pi/glimmer-fast.ts) now moves that line to the start of the first user message. It changes requests to Glimmer only, and Pi's saved sessions stay the same.

| First message in a new project | Before | After |
|---|---:|---:|
| Tokens reused | 870 | 2,127 |
| Time to the first token (s) | 9.46 and 9.47 | 0.31 and 0.31 |

Both runs used the same engine, an empty cache and two new folders. The model named its folder, read a file by absolute path and created a file in the right place, before and after.

## Project instructions

`AGENTS.md` and `CLAUDE.md` also came before the tool definitions, so a project with such a file could reuse only about 320 to 380 tokens. The extension now moves them to the first user message, in front of the folder. It marks the end of that part with `cache_control`. The engine then saves the prompt up to the mark, so later chats in the project do not read the file again. The engine keeps eight shared prefixes instead of six.

| Time to the first token (s), 1,000-character `AGENTS.md` | Before | After |
|---|---:|---:|
| First chat in the project | 15.6 and 15.0 | 2.9 and 2.1 |
| Later chat in the project | 0.74 | 0.40 |

Longer files take longer in the first chat, at about 135 tokens per second.

The move could have weakened the rules, so three tests compared both positions on five made-up projects. They cover commands, code style, forbidden files, reply format and questions late in a chat. Both positions passed 159 of 165 checks. All but one of the six misses after the move concerned a last line that must stand alone. An extra sentence that points to the instructions did not help. The [scripts and answers](results/pi-sessions/rules) are in the repository. The scripts also need a recorded Pi request, which is not included. The test cannot rule out a small difference, and it did not cover chats beyond about 7,300 tokens.

## Checks

- 48 native tests in each weight format, 18 tests in the main crate and 6 extension tests passed.
- A model test compared a partly reused system prompt with fresh evaluation. All cache bytes matched.
- A model test covered the chat snapshot, the date change and the reply after it.
- The tests for concurrent snapshots and committed draft branches passed again.

## Limits

Reading new text still dominates. Prefill runs at about 135 tok/s, so a 5,000-token file takes about 37 s. A server that stops within 3 seconds of a reply loses the latest part of that chat's snapshot.
