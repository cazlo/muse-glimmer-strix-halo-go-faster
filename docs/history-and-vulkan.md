# Design history and Vulkan prototype results

This page preserves the project's initial goals, the Vulkan prototype summary, and the progression of the HIP track from the earlier README.

## What this project set out to add

Fast HIP kernels for Muse Glimmer 1.5 30B on `gfx1151` are not new. What we found missing:

- **Measurements on Gorgon Halo**, comparing stock Vulkan and stock HIP with the same prompts on the same machine. Running the [other engines](other-engines.md) is outside the scope of this project's measurements; we use their published numbers (marked as reported, with their hardware) and read their MIT source.
- **Fast checking of long drafts on Vulkan**, without a ROCm install. The Vulkan prototype below does this. Upstream is working on it too; b13508 was faster here than b13489, but not enough.
- **The speed inside `llama-server`**, from Meta's own GGUF files, with vision, tool calls and other models still working, and with [Lemonade](https://github.com/lemonade-sdk/lemonade) as the first supported way to use it.

Changes that help more than this one model go upstream. The goal is that you need no converted weights and no boot parameters. If an unchanged upstream build passes our tests, we link that build instead of shipping our own. Delivery plans (release archive, container image, Lemonade backend) are in [architecture](architecture.md#delivery).

## Vulkan prototype (2026-12-25)

[Vulkan patches](../patches/vulkan/README.md) for llama.cpp b13489 make long drafts cheap to verify. Measured on one Gorgon Halo (Radeon 8065S), mostly with short prompts; on other GPUs they are untested.

- **Step time (measured):** 16 rows take 107 ms instead of 268 on a short prompt, and 112 to 115 ms instead of 277 behind a prompt of 2K tokens. Our target of 110 ms at 2K is just missed. At 30K they take 125 to 128 ms.
- **Speed (measured):** 16% more tok/s at 11 drafts on 12 new prompts (95% interval 12 to 24%), against stock at 6 or 7 drafts, whichever was faster for the prompt. With the 9 prompts we had chosen the draft lengths on it is 14% (9 to 21%).
- **Not reached:** the 25% we had aimed for on code. At 15 drafts it was 17% on 6 new prompts (3 to 27%), and 18% with the 3 older ones (7 to 32%). Prose varies widely, and some replies got slower, among them both prose answers behind long prompts.
- **Correctness:** one failure on limits fixed beforehand, and a pass in a follow-up on new prose. [Both are recorded](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness).

All figures, failed runs included, are in the [Vulkan prototype results](../results/2026-12-25-vulkan-prototype/README.md). To try it, [build it](../packaging/vulkan/README.md), set `GGML_VK_Q4K_WIDE16=1` and draft 11 tokens.

## Early HIP track progression (2026-12-25 and 2026-12-26)

1. **Stock HIP baseline:** [measured](../results/2026-12-25-hip-baseline/README.md) on Gorgon Halo. No jump above 8 rows (115.6 ms at 16 rows vs 268.5 stock Vulkan), about 6% slower on code than the Vulkan prototype, and 12 to 13% faster at reading prompts.
2. **Small HIP patch (`0001`):** [patches/hip/README.md](../patches/hip/README.md) shortened steps by 16% (96.8 vs 115.6 ms) on three code prompts with the same output, in a [quick sample](../results/2026-12-25-hip-small-patch/README.md) (one session, one pass per prompt).
3. **Uniform packed kernel (`0002` to `0005`):** [took 85.5 ms](../results/2026-12-25-hip-uniform-q4k/README.md) for 16 rows (with `0001`), against 96.8 with the small patch and 115.6 stock, needing 15.3 GB more GPU memory. One correctness limit fixed beforehand failed at 3 rows (6 changed greedy tokens vs limit 5), and a registered follow-up on five new code texts passed.
4. **Prompt reading (`0006` to `0014` and `fuse-glu/`):** measured on [one evening](../results/2026-12-25-hip-prompt-reading/README.md). The [wide kernel](../patches/hip/README.md#the-wide-kernel-0006-to-0008) on the converted weights read 2K tokens at 591 tok/s instead of 461 (6 reads), 20K at 564 instead of 450 (2 reads) and 60K at 471 instead of 399 (1 read); its mean KL is slightly above stock's. A separate [fusion](../patches/hip/README.md#the-fusion-fuse-glu) of stock's gate and up products saved 2.6% at 2K with the same output; the two gains do not add up. A [fusion inside the wide kernel](../patches/hip/README.md#fusion-inside-the-wide-kernel-0009-to-0014) reads 3 to 4% faster still (616 vs 593 at 2K, 587 vs 564 at 20K), with the same logits as without it ([results](../results/2026-12-26-hip-wide-fusion/README.md), few reads).
5. **Several slots (`patches/server/` 0001 to 0004):** an experimental [server patch](../patches/server/README.md) drafts for several slots in one pass (`--spec-draft-kv-unified`), off by default: +13.0% tok/s at 4 slots with 7 drafts and short code prompts in [two passes](../results/2026-12-25-draft-kv-unified/README.md) (no gain claimed at 15 drafts with long contexts; speed builds included two disabled test patches; on HIP a slot's drafts can depend on another slot's prompt, so use only for trusted concurrent work). Two more [server patches](../patches/server/README.md) fit the draft length to busy slots and keep a step together across idle-slot gaps ([results](../results/2026-12-25-server-slots/README.md)).
6. **Second machine and real agents:** the HIP kernels behave on the [Radeon 8060S](../results/2026-12-25-radeon-8060s/README.md) as on the 8065S. With four coding agents carrying out four finished plans on a Radeon 8060S ([all twelve runs](../results/2026-12-26-planned-tasks/README.md)), all hidden tests passed in every run: 14.5 and 13.2 min with `15,7,3,3` (two runs), 12.3 min with 7 drafts for four slots (one run), 10.6 min with `15,7,7,7` (one run, also the shortest thinking), and 17.6 min before the wide kernel and slot patches (one run). Chance in thinking length alone moved a run by more than a minute; reading took 20 to 23% less time per token.
