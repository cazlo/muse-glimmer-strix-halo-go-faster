# muse-glimmer-strix-halo-go-faster

Work towards running Meta's Muse Glimmer 1.5 30B faster on AMD Strix Halo and Gorgon Halo (`gfx1151`) in llama.cpp's `llama-server`, with [Lemonade](https://github.com/lemonade-sdk/lemonade) as the first supported way to use it.

**Status, 2026-12-24: design only.** There is no kernel, patch, release or download here. Two tracks are planned: a fix for the Vulkan backend first, then a HIP path. Whether each one builds its own code, ports existing code or contributes upstream depends on the measurements in [milestone 1](docs/roadmap.md#m1-measurement).

## Who it is for

People with a Ryzen AI Max+ 395 (Radeon 8060S) or Ryzen AI Max+ PRO 495 (Radeon 8065S) on Linux who run Muse Glimmer 1.5 with its DFlash-2 drafter, one request at a time, and want an ordinary llama.cpp server with vision and tool calls.

## A faster setting that needs no code

llama.cpp drafts 3 tokens per step unless told otherwise [[7]](docs/references.md#r7). On a Gorgon Halo, drafting 7 raised one coding prompt from 41.7 to 59.8 tok/s. Drafting 9 or more dropped it to 25.6 to 33.1 tok/s [[1]](docs/references.md#r1).

| Setting | 3 | 5 | **7** | 9 | 11 | 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--spec-draft-n-max`, tok/s on code | 41.7 | 51.3 | **59.8** | 25.6 | 29.4 | 33.1 |

Radeon 8065S, llama.cpp b13489 Vulkan, Mesa 26.3.2, temperature 0, one prompt, one run per setting. Other texts gain less or nothing. The details, and the likely cause of the drop, are in the [design](docs/design/muse-glimmer-1.5-gfx1151.md#3-measurements-on-gorgon-halo). A llama.cpp change merged after b13489 addresses that drop on other AMD GPUs [[13]](docs/references.md#r13). Its measurement on this machine is [pending](docs/design/muse-glimmer-1.5-gfx1151.md#b13508).

With plain `llama-server` (run with b13489, Vulkan):

```bash
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  --ctx-size 16384 --parallel 1 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 18080
```

With Lemonade (**untested**; needs a version whose model list has `Muse-Glimmer-1.5-30B-GGUF`, which v2026.52.0 does not [[41]](docs/references.md#r41)):

```bash
lemonade load Muse-Glimmer-1.5-30B-GGUF --llamacpp vulkan \
  --llamacpp-args "--spec-draft-n-max 7" --save-options
```

The model files are Meta's, from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) [[4]](docs/references.md#r4).

## What already exists

Several projects already run this model with their own `gfx1151` kernels. If you want speed today, try them first. **These are their published numbers, not ours.** Prompts, weights, power limits and settings differ, so the rows cannot be ranked against each other or against the table above.

| Project | Their figure, one user, with drafter | Hardware | Licence |
| --- | --- | --- | --- |
| [Muse Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension) | 78.8 code, 82.6 maths, 25.5 prose; 15.4 without drafter; reads prompts at 793 tok/s [[17]](docs/references.md#r17) | Ryzen AI Max+ 395 | MIT |
| [libosmos](https://github.com/mrsirg97-rgb/libosmos) | 60.8; 14.6 without drafter [[22]](docs/references.md#r22) | Ryzen AI Max+ 395 | MIT |
| [libstrix](https://github.com/asf0/libstrix) | 44.6 with INT4 weights [[23]](docs/references.md#r23) | Strix Halo | GPL-3.0 |
| [Loom package](https://huggingface.co/loom-fun/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom), installs through Lemonade | 44.0 short prompt, 42.2 at 32K; reads at 592 to 616 tok/s from 8K to 32K; no image input [[25]](docs/references.md#r25) | Ryzen AI Max+ 395 at 85 W | Runtime Apache-2.0, package MIT |
| [hipEngine](https://github.com/shisa-ai/hipEngine) | 36.8; 14.0 without drafter [[26]](docs/references.md#r26) | `gfx1151` | AGPL-3.0 |
| [muse-inference](https://github.com/meta-models/muse-inference) (Meta) | 31 to 55 when drafting 15 [[27]](docs/references.md#r27) | Ryzen AI Max+ 395 | Apache-2.0 |

Lemonade also offers two llama.cpp forks tuned for this chip, `llamacpp:halobox` (ROCm) and `llamacpp:nathanw` (Vulkan) [[28]](docs/references.md#r28) [[29]](docs/references.md#r29). We found no published figures from them for this model.

[glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (MIT) is a llama.cpp patch for NVIDIA cards with the same aim: 192 tok/s against 113 for stock on a tuned RTX 3090 [[21]](docs/references.md#r21).

## What this project adds

Fast HIP kernels for this model on `gfx1151` are not new. These things are missing or not public, as far as we found, and they are the reason for this repository:

- **Measurements on Gorgon Halo.** We found none in the projects above.
- **One comparison** of stock Vulkan, stock HIP, Gufo and Loom with the same prompts on the same machine, with raw results.
- **The speed inside `llama-server`**, from Meta's own GGUF files, with vision, tool calls and other models still working.
- **A Vulkan path** that verifies long drafts quickly, without a ROCm install. The same work should help prompt reading and other models with long drafts.
- **Changes sent upstream** wherever they help more than this one model.

If a stock llama.cpp build already does the job on a backend, that release is just the settings and the build to use.

## Planned use

None of this exists yet; see [architecture](docs/architecture.md#delivery).

1. A Linux `llama-server` build as a GitHub release asset, for Vulkan first and HIP later. With Lemonade: unpack it under `/opt` and set `llamacpp.vulkan_bin` (or `llamacpp.rocm_bin`) to its folder. Without Lemonade: start the same binary directly.
2. The same build as a container image.
3. A Lemonade backend, installed with one command, if the Lemonade maintainers accept it.

You will not need to convert weights or set kernel boot parameters.

## Documents

- [Design: Muse Glimmer 1.5 on gfx1151](docs/design/muse-glimmer-1.5-gfx1151.md)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Corrections to the initial research](docs/corrections.md)
- [References](docs/references.md)
- [Rules for coding agents](AGENTS.md)

These documents were drafted and audited with AI models; [credits](docs/references.md#credits) say which.

## Licence

[MIT](LICENSE) for this repository. Model weights are not included; they are Apache-2.0 and come with Meta's usage policy [[4]](docs/references.md#r4). Not affiliated with AMD, Meta, Lemonade or llama.cpp.
