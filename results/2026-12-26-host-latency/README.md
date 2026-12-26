# Host latency before a request's first step, 2026-12-26

**One machine, CPU only, single run.** The [patches 0005 to 0007](../../patches/server/README.md#host-tokenization-0005-to-0007) cache compiled `std::regex` objects in `src/unicode.cpp` (on by default; `LLAMA_UNICODE_REGEX_CACHE=0` turns it off) and add an opt-in per-model chat part token cache in `llama-server` (`LLAMA_SERVER_TOK_CACHE=1`, off by default).

- **With `--mmproj` across 145 recorded agent requests (measured, single run):** tokenization time drops from **22.52 s** to **6.33 s** with the regex cache alone, and to **0.14 s** with both caches. Total pre-step host time drops from **24.41 s** to **7.72 s** and **1.46 s** (-22.95 s vs stock) at 0.98 MiB RAM (462 entries, 60,816 hits, 503 misses).
- **Exact tokens:** 145 of 145 requests match stock token for token with `LLAMA_SERVER_TOK_CACHE=1` and with `LLAMA_SERVER_TOK_CACHE=verify`, both without and with `--mmproj`.
- **Without `--mmproj`** we checked the tokens, but did not time the final patches. Before the patches tokenization took about as long there (23.00 s, one run).

`python3 tables.py` computes the tables from the files in this folder.

## Setup

Gorgon Halo (AMD Ryzen AI Max+ PRO 495, CPU only, `vocab_only=true`, `mtmd use_gpu=false`, `warmup=false`, zero GPU time). Base: llama.cpp b13489 with the published HIP and server patches plus 0005 to 0007. Workload: 145 chat requests recorded from the four planned coding-agent tasks (prompt lengths up to 54K tokens; prompts are not published).

## 145 requests with `--mmproj` (measured, one run)

[`mmproj-summary.csv`](mmproj-summary.csv). Bucket medians cover requests in the 25K to 35K (`30K`), 35K to 45K (`40K`) and 45K+ (`50K`) token ranges.

| Case (`--mmproj`, 145 requests) | Tokenize sum, s | Tokenize median 30K / 40K / 50K, ms | Total host sum, s | Host median 30K / 40K / 50K, ms |
| --- | ---: | ---: | ---: | ---: |
| Stock (`LLAMA_UNICODE_REGEX_CACHE=0`, cache off) | 22.52 | 106.6 / 144.3 / 216.6 | 24.41 | 115.1 / 156.0 / 234.5 |
| Regex cache alone (`0005`) | 6.33 | 33.8 / 43.0 / 54.9 | 7.72 | 39.1 / 51.0 / 69.8 |
| Regex + token cache (`0005` + `0006`, `LLAMA_SERVER_TOK_CACHE=1`) | **0.14** | **0.3 / 0.3 / 0.3** | **1.46** | **5.8 / 8.2 / 14.7** |

- **Why tokenization dominated (measured, without `--mmproj`):** in a per-stage breakdown of the same 145 requests before caching ([`stage-breakdown-no-mmproj.csv`](stage-breakdown-no-mmproj.csv)), `tokenize_ms` accounted for **23.00 s of 24.67 s (93.2%)** of pre-step host time; JSON parsing, chat template rendering, longest-common-prefix matching and sampler setup together took 1.67 s.
- **Projected server impact (projected, not directly measured with `--mmproj`):** on a `--mmproj` server with `0005` + `0006`, about 20 to 23 s saved across a one-agent four-task run and 1 to 4 s across four concurrent agents (where host work overlaps with GPU steps of other slots), at about 1 MiB RAM; with `0005` alone, about 16 s for one agent.

## Correctness checks (measured)

[`checks.csv`](checks.csv).

| Suite | Result |
| --- | --- |
| `ctest -R ^test-chat-tokenize-cache$` (`qwen2` and `phi-3` vocab GGUFs) | **40 checks, 0 failures** (0.76 s), including reload with identical tokens and changed BPE merges at the exact same vocab address (`34` vs `142` tokens), negative `verify` mismatch throwing `std::runtime_error`, and cross-vocab reload |
| Full Glimmer vocab + `--mmproj` unit and 145-request suite | **671 checks, 0 failures** (one count for both, without and with `--mmproj`): disabled values (`unset`, `""`, `0`, `off`, `false`, bogus), rising hit counters (`1`, `on`, `true`, `verify`), history edits, tool edits, special tokens in user/assistant/tool text with alternating `chat_input_special`, template kwargs and continuation flags, 4 KiB byte cap and 10 KB oversized part, 4-thread concurrency, non-empty `files` marker-count error bypass, and **145/145** exact token equality both without and with `--mmproj` |

## Not covered

- Live GPU replay with `--mmproj` loaded (these measurements are CPU-only).
- Real image or video requests (non-empty `files`) and prompts containing the session media marker bypass `0006` and run stock `mtmd_tokenize_from_parts` (still accelerated by `0005`).
- Live sleep/wake concurrency under load (reload tests replace caches in unit tests; cache ownership and locking on sleep/reload were checked by code review).
- The 671 checks after the last change to `0007`, which only changed how the test finds the Glimmer model file; the 40 checks of `ctest` were repeated on it.
- The exact published patch set has not been built or run. Our builds held other patches too.
