# Draft length on stock Vulkan, 2026-12-24

One machine, one evening, several server starts, two builds, single runs. Good for seeing the shape of the curve, not for small differences: repeats of the code prompt at 7 drafts gave 103.2 to 107.6 ms per step, a spread of 4%.

**Setup:** Framework Desktop, Ryzen AI Max+ PRO 495, Radeon 8065S (`gfx1151`, 40 CUs), 192 GB LPDDR5X (the chip is rated for 8533 MT/s; the actual rate was not read), Fedora 45, Linux 7.3.10, Mesa 26.3.2 RADV, `tuned` profile "balanced", llama.cpp b13489 Vulkan, and b13508 for the last three series. Models: Meta's [target and DFlash drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) in `Q4_K`. Temperature 0, seed 1, 16,384 tokens of context, one request at a time, no prompt cache.

| File | Content |
| --- | --- |
| [`results.jsonl`](results.jsonl) | One line per request, in the order they ran |
| [`timings-b13489-15-drafts.txt`](timings-b13489-15-drafts.txt) | Time per operation at 15 drafts, from llama.cpp's Vulkan timing log |
| [`prompts.json`](prompts.json) | Prompt text, token limit and reasoning effort |
| [`sweep.py`](sweep.py) | The runner for the next session. `results.jsonl` came from an earlier version with the same requests but without the safety checks. This one was tested against a stub server only |

**Series** in `results.jsonl`:

| Series | What it is |
| --- | --- |
| `first` | Code and one prose prompt at 0 to 15 drafts. The prose limit was 700 tokens |
| `narrow tiles off` | `GGML_VK_DISABLE_NARROW_MUL_MAT=1` |
| `nine rows` | 8 drafts, stock settings |
| `more prompts` | Five prompts at 3, 5, 6 and 7 drafts |
| `integer dot product off` | `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` |
| `timing log` | `GGML_VK_PERF_LOGGER=1`, which slows the run (324 against 292 ms per step). Do not compare its speed |
| `b13508, code` | The first build with [pull request 34507](https://github.com/ggml-org/llama.cpp/pull/34507), stock settings |
| `b13508, more prompts` | The five prompts again, at 15 and 7 drafts |
| `b13508, integer dot product off` | `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` |

**Reading the fields.** `series`, `build` and `env` were added afterwards from the notes of the session; the earlier runner did not record them. `draft_max` is `--spec-draft-n-max`; a full draft of N is verified in N + 1 rows. `tok_s` is the server's own figure. `tok_per_step` and `ms_per_step` are estimates: steps are counted as output tokens minus accepted drafts, which includes the first token and the edges of the request. `draft-dflash` and `draft-dflash2` select the same code for this drafter. Many prose and all reasoning runs reached the token limit before the answer began, so they mostly measure reasoning text.
