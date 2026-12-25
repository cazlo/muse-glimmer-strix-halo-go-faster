# Benchmark scripts

Python 3 standard library only. Each script explains its arguments at the top. They start `llama-server` on 127.0.0.1:18080 and stop only what they started. Let nothing else use the GPU or much of the CPU meanwhile.

| Script | Use |
| --- | --- |
| `parity.py`, then `step_table.py` | Builds or settings against each other: one prompt, alternating order, ms per step |
| `text.py`, then `text_table.py`, `gain_ci.py` or `gain_table.py` (old prompts only) | Fixed prompts to the end of the answer: tok/s per prompt, paired gains per pass, or gains with a bootstrap interval over prompts. `prompts.py` is the set for choosing settings, `prompts_new.py` the set for the result |
| `long.py`, then `long_table.py` | Two tasks over a source file of llama.cpp b13489, about 2K or 32K tokens: ms per step, tok/s and reading speed behind long prompts. The source tree can be `work/src` from our [build](../packaging/vulkan/README.md) |
| `variants.py` | Settings against each other on single matrix products, with the paths taken and a comparison of the values. Needs patches 0004 and 0006 of the [series](../patches/vulkan/README.md) |
| `pair_ci.py` | Any two settings from `text.py` against each other: gain per prompt with a bootstrap interval, and all tokens divided by all time |
| `watch.py` | Runs a HIP job, looks for progress and for GPU messages in the kernel log, and freezes the runner instead of killing a hung server |
| `step_split.py` | Splits a drafted step on HIP into its parts, from a rocprofv3 kernel trace |
| `perf_table.py` | Median and spread of repeated `test-backend-ops perf` runs as CSV |
| `draftlog.py`, then `pipeline_table.py` or `inmodel_table.py` | One logged run: with `GGML_VK_LOG_MUL_MAT=1` the pipelines (needs patch 0006), with `GGML_VK_PERF_LOGGER=1` the times inside the model |

To compare settings that are environment variables, give the server scripts a small wrapper that sets the variable and starts `llama-server`. Call the baseline `stock`. A `patched.sh` for the prototype:

```sh
#!/bin/sh
GGML_VK_Q4K_WIDE16=1 exec out/prototype/llama-server "$@"
```

The chat template writes today's date into the prompt, which changes the replies. The server scripts pass a fixed date; `PROMPT_DATE` sets another.

Example, with `T` and `D` as the paths of target and drafter:

```bash
python3 bench/parity.py "$T" "$D" 2 7,15 stock=./stock.sh patched=./patched.sh > steps.jsonl
python3 bench/step_table.py steps.jsonl
```
