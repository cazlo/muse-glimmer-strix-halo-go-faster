# muse-glimmer-strix-halo-go-faster

Work towards running Meta's Muse Glimmer 1.5 30B faster on AMD Strix Halo and Gorgon Halo (`gfx1151`) in llama.cpp's `llama-server`, with [Lemonade](https://github.com/lemonade-sdk/lemonade) as the first supported way to use it.

**Status, 2026-12-26: prototypes for Vulkan and HIP, not a release.** [Vulkan patches](patches/vulkan/README.md) for llama.cpp b13489 make long drafts cheap to verify. Measured on one Gorgon Halo, mostly with short prompts; on other GPUs they are untested.

- **Step time:** 16 rows take 107 ms instead of 268 on a short prompt, and 112 to 115 ms instead of 277 behind a prompt of 2K tokens. Our target of 110 ms at 2K is just missed. At 30K they take 125 to 128 ms.
- **Speed:** 16% more tok/s at 11 drafts on 12 new prompts (95% interval 12 to 24%), against stock at 6 or 7 drafts, whichever was faster for the prompt. With the 9 prompts we had chosen the draft lengths on it is 14% (9 to 21%).
- **Not reached:** the 25% we had aimed for on code. At 15 drafts it was 17% on 6 new prompts (3 to 27%), and 18% with the 3 older ones (7 to 32%). Prose varies widely, and some replies got slower, among them both prose answers behind long prompts.
- **Correctness:** one failure on limits fixed beforehand, and a pass in a follow-up on new prose. [Both are recorded](docs/design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness).

All figures, failed runs included, are in the [results](results/2026-12-25-vulkan-prototype/README.md). To try it, [build it](packaging/vulkan/README.md), set `GGML_VK_Q4K_WIDE16=1` and draft 11 tokens. A HIP path is the second track. Stock HIP is [measured](results/2026-12-25-hip-baseline/README.md): on code it is about 6% slower than the prototype. A [small HIP patch](patches/hip/README.md) shortened its steps by 16% on three code prompts, with the same output. That is a [quick sample](results/2026-12-25-hip-small-patch/README.md) from one session, one pass per prompt, and a full test is open. A [HIP kernel with converted weights](patches/hip/README.md#the-uniform-kernel-0002-to-0005) took 85.5 ms for 16 rows, against 96.8 with the small patch and 115.6 stock, and needs 15 GB more memory. One correctness limit fixed beforehand failed at 3 rows, and a registered follow-up on new code passed. These too are [quick samples](results/2026-12-25-hip-uniform-q4k/README.md), not a full test. For reading prompts there are two more HIP prototypes, both off by default and measured on [one evening](results/2026-12-25-hip-prompt-reading/README.md). A [wide kernel](patches/hip/README.md#the-wide-kernel-0006-to-0008) on the converted weights read 2K tokens at 591 tok/s instead of 461 (6 reads) and 60K at 471 instead of 399 (1 read); its mean KL is slightly above stock's. A [fusion](patches/hip/README.md#the-fusion-fuse-glu) of stock's gate and up products saved 2.6% at 2K with the same output. The two gains do not add up. A [fusion inside the wide kernel](patches/hip/README.md#fusion-inside-the-wide-kernel-0009-to-0014) reads 3 to 4% faster still, with the same logits as without it ([results](results/2026-12-26-hip-wide-fusion/README.md), few reads). An experimental [server patch](patches/server/README.md) drafts for several slots in one pass, off by default: 13% more tok/s at 4 slots with 7 drafts and short code prompts, in [two passes](results/2026-12-25-draft-kv-unified/README.md). On HIP a slot's drafts can then depend on another slot's prompt, so isolation between requests is not established. Use this experiment only for trusted concurrent work. Seven drafts is the best-supported starting point in two passes per setting on one machine. We claim no gain at fifteen drafts with long contexts. Speed builds of the patch included two disabled test patches. Sustained throughput remains untested. Two more [server patches](patches/server/README.md), also off by default, fit the draft length to the number of busy slots and keep a step together when an idle slot lies between busy ones ([results](results/2026-12-25-server-slots/README.md)).

**The HIP parts together,** [build and command](patches/README.md): on a Radeon 8060S, four coding agents at once carried out four finished plans in 14.5 and 13.2 minutes, with all hidden tests passed. With 7 drafts instead of 3 for four busy slots it was 12.3, and with 7 for three and four 10.6, in one run each; the last one also had the shortest thinking. With the kernels for 3 to 16 rows and one drafter pass for all slots alone it was 17.6, also in one run. **These are few runs, and chance in the length of the thinking alone moved a run by more than a minute.** What does not depend on it: reading took 20 to 23% less time per token. There is no run with stock kernels to compare with. [All runs](results/2026-12-26-planned-tasks/README.md). The HIP kernels do on the [Radeon 8060S](results/2026-12-25-radeon-8060s/README.md) what they do on the 8065S.

It is for people with a Ryzen AI Max+ 395 (Radeon 8060S) or Ryzen AI Max+ PRO 495 (Radeon 8065S) on Linux who run this model with its DFlash-2 drafter, one request at a time, and want an ordinary llama.cpp server with vision and tool calls.

## Settings for stock llama.cpp

llama.cpp drafts at most 3 tokens per step by default [[7]](docs/references.md#r7). Longer drafts helped code and reasoning here, but not all prose:

| tok/s at `--spec-draft-n-max` | 3 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: |
| Code | 41.7 | 53.2 | 57.1 | 62.1 |
| Reasoning | 36.7 | 40.9 | 42.4 | 48.6 |
| Prose 1 | 27.2 | 33.9 | 32.9 | 24.4 |
| Prose 2 | 27.2 | 25.7 | 26.3 | 26.2 |
| Prose 3 | 23.3 | 25.2 | 24.6 | 22.9 |

Single runs on one Gorgon Halo (Radeon 8065S), llama.cpp b13489 Vulkan, temperature 0 [[1]](docs/references.md#r1). Differences of a few percent mean nothing. All four reasoning runs and several prose runs reached their token limit before the answer began. These are exploratory settings; a tested recommendation is part of [milestone 1](docs/roadmap.md#m1-measurement).

- **Use 6.** A later series of [21 prompts](results/2026-12-25-vulkan-prototype/speed-by-prompt.md) with finished answers decides between 6 and 7: 6 was faster on all 9 code prompts, all 4 reasoning prompts and both JSON prompts, by 0.4 to 13%. That overrules the table above, where 7 leads on code and reasoning.
- **Prose is open:** 7 was faster on 4 of 6 prose prompts, by up to 74%, and slower on the other two.
- **Not above 7:** from 8 drafts on, each step takes 2.7 times as long, and code falls to 22 to 33 tok/s. With b13508, which contains a change aimed at this [[13]](docs/references.md#r13), it was about 2 times and 33 to 46 tok/s, so [7 was still faster](docs/design/muse-glimmer-1.5-gfx1151.md#b13508).

With plain `llama-server`, from the folder that holds the two files from [Meta's GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF):

```bash
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 6 \
  --ctx-size 16384 --parallel 1 --cache-ram 0 --jinja \
  --host 127.0.0.1 --port 18080
```

These are the settings of the measurement, with the 6 drafts we recommend. For daily use drop `--cache-ram 0`, raise `--ctx-size`, and add `--mmproj` with Meta's projector file for images.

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
- **Fast checking of long drafts on Vulkan**, without a ROCm install. The prototype does this. Upstream is working on it too; b13508 was faster here than b13489, but not enough.
- **The speed inside `llama-server`**, from Meta's own GGUF files, with vision, tool calls and other models still working.

Changes that help more than this one model go upstream.

## Planned use

A Linux `llama-server` build as a GitHub release asset, for Vulkan first and then for HIP. If an unchanged upstream build passes our tests, we link that build with our test record and settings instead. You unpack it and point Lemonade at the folder, or start it directly. A container image and a Lemonade backend may follow. The goal is that you need no converted weights and no boot parameters. See [architecture](docs/architecture.md#delivery).

## Documents

- [Design](docs/design/muse-glimmer-1.5-gfx1151.md), [architecture](docs/architecture.md), [roadmap](docs/roadmap.md)
- Results with prompts and data: [Vulkan prototype](results/2026-12-25-vulkan-prototype/README.md), [stock HIP](results/2026-12-25-hip-baseline/README.md), [small HIP patch, quick sample](results/2026-12-25-hip-small-patch/README.md), [uniform HIP kernel and power modes, quick samples](results/2026-12-25-hip-uniform-q4k/README.md), [one drafter pass for all slots, quick samples](results/2026-12-25-draft-kv-unified/README.md), [faster prompt reading on HIP](results/2026-12-25-hip-prompt-reading/README.md), [fusion inside the wide HIP kernel](results/2026-12-26-hip-wide-fusion/README.md), [drafts by busy slots and slot gaps](results/2026-12-25-server-slots/README.md), [a Radeon 8060S](results/2026-12-25-radeon-8060s/README.md), [four planned tasks with real agents](results/2026-12-26-planned-tasks/README.md), [draft length on stock Vulkan](results/2026-12-24-draft-length/README.md)
- Patches for [Vulkan](patches/vulkan/README.md), [HIP](patches/hip/README.md) and the [server](patches/server/README.md), and [how the HIP parts work together](patches/README.md), build scripts for [Vulkan](packaging/vulkan/README.md) and [HIP](packaging/hip/README.md), [benchmark scripts](bench/README.md), [correctness harness](reference/README.md)
- [References and credits](docs/references.md), [corrections to the initial research](docs/corrections.md)
- [Rules for coding agents](AGENTS.md)

These documents were drafted and audited with AI models; the [credits](docs/references.md#credits) say which.

## Licence

[MIT](LICENSE) for this repository. The patches and parts of `reference/` contain code from llama.cpp, also [MIT](LICENSES/llama.cpp.txt). Model weights are not included; they are Apache-2.0 and come with Meta's usage policy [[4]](docs/references.md#r4). Not affiliated with AMD, Meta, Lemonade or llama.cpp.
