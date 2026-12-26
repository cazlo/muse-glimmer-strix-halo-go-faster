# Settings for stock llama.cpp

Exploratory settings measured on stock llama.cpp b13489 before our HIP and Vulkan prototypes.

llama.cpp drafts at most 3 tokens per step by default [[7]](references.md#r7). Longer drafts helped code and reasoning here, but not all prose:

| tok/s at `--spec-draft-n-max` | 3 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: |
| Code | 41.7 | 53.2 | 57.1 | 62.1 |
| Reasoning | 36.7 | 40.9 | 42.4 | 48.6 |
| Prose 1 | 27.2 | 33.9 | 32.9 | 24.4 |
| Prose 2 | 27.2 | 25.7 | 26.3 | 26.2 |
| Prose 3 | 23.3 | 25.2 | 24.6 | 22.9 |

Single runs on one Gorgon Halo (Radeon 8065S), llama.cpp b13489 Vulkan, temperature 0 [[1]](references.md#r1). Differences of a few percent mean nothing. All four reasoning runs and several prose runs reached their token limit before the answer began. These are exploratory settings; a tested recommendation is part of [milestone 1](roadmap.md#m1-measurement).

- **Use 6 on stock Vulkan.** A later series of [21 prompts](../results/2026-12-25-vulkan-prototype/speed-by-prompt.md) with finished answers decides between 6 and 7: 6 was faster on all 9 code prompts, all 4 reasoning prompts and both JSON prompts, by 0.4 to 13%. That overrules the table above, where 7 leads on code and reasoning.
- **Prose is open:** 7 was faster on 4 of 6 prose prompts, by up to 74%, and slower on the other two.
- **Not above 7 on stock Vulkan:** from 8 drafts on, each step takes 2.7 times as long, and code falls to 22 to 33 tok/s. With b13508, which contains a change aimed at this [[13]](references.md#r13), it was about 2 times and 33 to 46 tok/s, so [7 was still faster](design/muse-glimmer-1.5-gfx1151.md#b13508).
- **On stock HIP:** there is no jump above 8 rows, so 15 drafts is fastest for one slot. See the [stock HIP baseline](../results/2026-12-25-hip-baseline/README.md).

With plain `llama-server`, from the folder that holds the two files from [Meta's GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF):

```bash
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 6 \
  --ctx-size 16384 --parallel 1 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 18080
```

These are the settings of the measurement, with the 6 drafts we recommend for stock Vulkan. For daily use drop `--cache-ram 0`, raise `--ctx-size`, and add `--mmproj` with Meta's projector file for images.

With Lemonade (**untested**), for a single load. The model must be in your version's list; v2026.52.0 does not have it [[46]](references.md#r46).

```bash
lemonade load Muse-Glimmer-1.5-30B-GGUF --llamacpp vulkan \
  --llamacpp-args "--spec-draft-n-max 6"
```
