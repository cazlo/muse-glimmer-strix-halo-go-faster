# muse-glimmer-strix-halo-go-faster

Work towards running Meta's Muse Glimmer 1.5 30B faster on AMD Strix Halo and Gorgon Halo (`gfx1151`) in llama.cpp's `llama-server`, with [Lemonade](https://github.com/lemonade-sdk/lemonade) as the first supported way to use it.

**Status, 2026-12-24: design and first measurements.** There is no kernel, patch or release yet. Two tracks are planned: a fix for the Vulkan backend, which ships first, and a HIP path, which may start now with a source study. Whether each builds its own code, ports existing code or contributes upstream depends on [measurements](docs/roadmap.md#m1-measurement) of stock llama.cpp, reported numbers from other engines and reading their MIT source.

It is for people with a Ryzen AI Max+ 395 (Radeon 8060S) or Ryzen AI Max+ PRO 495 (Radeon 8065S) on Linux who run this model with its DFlash-2 drafter, one request at a time, and want an ordinary llama.cpp server with vision and tool calls.

## Settings to try today

llama.cpp drafts at most 3 tokens per step by default [[7]](docs/references.md#r7). Longer drafts helped code and reasoning here, but not all prose:

| tok/s at `--spec-draft-n-max` | 3 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: |
| Code | 41.7 | 53.2 | 57.1 | 62.1 |
| Reasoning | 36.7 | 40.9 | 42.4 | 48.6 |
| Prose 1 | 27.2 | 33.9 | 32.9 | 24.4 |
| Prose 2 | 27.2 | 25.7 | 26.3 | 26.2 |
| Prose 3 | 23.3 | 25.2 | 24.6 | 22.9 |

Single runs on one Gorgon Halo (Radeon 8065S), llama.cpp b13489 Vulkan, temperature 0 [[1]](docs/references.md#r1). Differences of a few percent mean nothing. All four reasoning runs and several prose runs reached their token limit before the answer began. These are exploratory settings; a tested recommendation is part of [milestone 1](docs/roadmap.md#m1-measurement).

- **Mostly code or reasoning:** try 7.
- **Mixed use:** 5 or 6 is the safer choice.
- **Not above 7:** from 8 drafts on, each step takes 2.7 times as long, and code falls to 22 to 33 tok/s. With b13508, which contains a change aimed at this [[13]](docs/references.md#r13), it was about 2 times and 33 to 46 tok/s, so [7 was still faster](docs/design/muse-glimmer-1.5-gfx1151.md#b13508).

With plain `llama-server`, from the folder that holds the two files from [Meta's GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF):

```bash
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 6 \
  --ctx-size 16384 --parallel 1 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 18080
```

These are the settings of the measurement. For daily use drop `--cache-ram 0`, raise `--ctx-size`, and add `--mmproj` with Meta's projector file for images.

With Lemonade (**untested**), for a single load. The model must be in your version's list; v2026.52.0 does not have it [[46]](docs/references.md#r46).

```bash
lemonade load Muse-Glimmer-1.5-30B-GGUF --llamacpp vulkan \
  --llamacpp-args "--spec-draft-n-max 6"
```

## What already exists

Several projects already run this model with their own `gfx1151` kernels. If you want speed today, try them first. **These are their published numbers, not ours.** Prompts, weights, power limits and output lengths differ, so the rows cannot be ranked against each other or against the table above.

| Project | Their tok/s, one user, with drafter | Hardware | Licence |
| --- | --- | --- | --- |
| [Muse Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension) | 78.8 code, 82.6 maths, 25.5 prose; 15.4 without drafter; reads prompts at 793 [[17]](docs/references.md#r17) | Ryzen AI Max+ 395 | MIT |
| [libosmos](https://github.com/mrsirg97-rgb/libosmos) | 95.3 in a coding session, 60.8 in a 2K-prompt test; 14.6 without drafter; reads prompts at 662 [[22]](docs/references.md#r22) | Ryzen AI Max+ 395 | MIT |
| [libstrix](https://github.com/asf0/libstrix) | 44.6; reads prompts at 912 [[23]](docs/references.md#r23) | Strix Halo | GPL-3.0 |
| [Loom package](https://huggingface.co/loom-fun/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom), installs through Lemonade | 44.0 short prompt, 42.2 at 32K; reads prompts at 578 to 616; no image input [[25]](docs/references.md#r25) | Strix Halo at 85 W | Package MIT, runtime Apache-2.0 with LLVM exceptions |
| [hipEngine](https://github.com/shisa-ai/hipEngine) | 36.8; 14.0 without drafter [[26]](docs/references.md#r26) | `gfx1151` | AGPL-3.0 |
| [muse-inference](https://github.com/meta-models/muse-inference) (Meta) | 31 to 55 when drafting 15 [[27]](docs/references.md#r27) | Ryzen AI Max+ 395 | Apache-2.0 |

Lemonade also offers two llama.cpp forks tuned for this chip, `llamacpp:halobox` (ROCm) and `llamacpp:nathanw` (Vulkan) [[28]](docs/references.md#r28) [[29]](docs/references.md#r29); we found no published figures from them for this model. [glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT) is a llama.cpp patch with the same aim for NVIDIA cards [[21]](docs/references.md#r21).

## What this project adds

Fast HIP kernels for this model on `gfx1151` are not new. What we found missing:

- **Measurements on Gorgon Halo**, comparing stock Vulkan and stock HIP with the same prompts on the same machine. Running the other engines above is outside the scope of this project's measurements; we use their published numbers (marked as reported, with their hardware) and read their MIT source.
- **Fast checking of long drafts on Vulkan**, without a ROCm install. Upstream is working on it; b13508 was faster here, but not enough.
- **The speed inside `llama-server`**, from Meta's own GGUF files, with vision, tool calls and other models still working.

Changes that help more than this one model go upstream.

## Planned use

A Linux `llama-server` build as a GitHub release asset, for Vulkan first and then for HIP. If an unchanged upstream build passes our tests, we link that build with our test record and settings instead. You unpack it and point Lemonade at the folder, or start it directly. A container image and a Lemonade backend may follow. The goal is that you need no converted weights and no boot parameters. See [architecture](docs/architecture.md#delivery).

## Documents

- [Design](docs/design/muse-glimmer-1.5-gfx1151.md), [architecture](docs/architecture.md), [roadmap](docs/roadmap.md)
- [Raw results, prompts and script](results/2026-12-24-draft-length/README.md)
- [References and credits](docs/references.md), [corrections to the initial research](docs/corrections.md)
- [Rules for coding agents](AGENTS.md)

These documents were drafted and audited with AI models; the [credits](docs/references.md#credits) say which.

## Licence

[MIT](LICENSE) for this repository. Model weights are not included; they are Apache-2.0 and come with Meta's usage policy [[4]](docs/references.md#r4). Not affiliated with AMD, Meta, Lemonade or llama.cpp.
