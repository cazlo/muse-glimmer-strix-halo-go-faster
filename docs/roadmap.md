# Roadmap

Status: 2026-12-26. M0, the first set of documents, is done. V1 has a [prototype](../results/2026-12-25-vulkan-prototype/README.md) but no release. M1 is still open: stock Vulkan lacks its repeats and longer contexts, and [stock HIP](../results/2026-12-25-hip-baseline/README.md) was measured once, up to 30K. H1 has a [small patch](../patches/hip/README.md) with a [quick sample](../results/2026-12-25-hip-small-patch/README.md) and a [kernel with converted weights](../patches/hip/README.md#the-uniform-kernel-0002-to-0005) with [quick samples](../results/2026-12-25-hip-uniform-q4k/README.md), and has not passed. The [second item of M1](#m1-measurement), which shader runs above 8 rows, is [answered](design/muse-glimmer-1.5-gfx1151.md#5-the-jump-above-8-rows).

Two tracks are planned, and both are meant to ship:

- **Vulkan, first.** It needs no ROCm install. Upstream has already removed part of the known problem.
- **HIP, second.** It is planned whatever the Vulkan track achieves, and gives the most control over the chip. Work on it may start now with a source study, alongside the Vulkan work. It does not wait for V1 to close or pause.

Open for each track is how it gets its speed: a contribution upstream, a port with attribution, or our own code. [M1](#m1-measurement) supplies the evidence.

| Milestone | Track | Starts after |
| --- | --- | --- |
| [M1: measurement](#m1-measurement) | both | |
| [V1: first Vulkan release](#v1-first-vulkan-release) | Vulkan | M1 steps 1 and 2 for prototypes, ports and new kernels; all of M1 for a release |
| [V2: the rest of Vulkan](#v2-the-rest-of-vulkan) | Vulkan | V1 |
| [H1: one fast HIP width](#h1-one-fast-hip-width) | HIP | now, with a source study and then a kernel; its speed gate needs the stock HIP baseline (M1 step 3) |
| [H2: first HIP release](#h2-first-hip-release) | HIP | M1 step 3 and the [decision on supervision](architecture.md#supervision). It ships after H1 has passed |
| [L1: container and Lemonade backend](#l1-container-and-lemonade-backend) | both | a release with users |

All thresholds are choices of this project, not measurements.

## How speed is judged

These rules apply to every speed gate below.

- **Kernels first.** Changes are compared with `test-backend-ops perf -o MUL_MAT` on the model's own matrix shapes at 1 to 17 rows. This separates kernel time from drafting luck, and small differences can be resolved.
- **Then the server.** Gain = candidate / control - 1. Each prompt gives the median of ten such values, run in alternating order. The result is the median over **held-out** prompts, with 95% bounds from resampling prompts and pairs. Settings of both sides are locked on separate tuning prompts first.
- **A stated gain is met** if the lower 95% bound is at or above it. Unless a gate says otherwise, the gain is taken over the code and reasoning prompts together.
- **"No regression"** means that the lower 95% bound is above -5% in the server for every group of prompts, prose included, and above -2% in the kernel test at 1 to 8 rows and for prompt reading.
- **An inconclusive result**, where the bounds lie on both sides of the limit, does not pass: more prompts or pairs are run, up to a number fixed beforehand, and after that it counts as not met.
- All contexts and groups are reported, whether they are part of the gate or not.
- **Control.** Stock llama.cpp of the same tag and backend, at its own best draft length. For a fix that is already upstream, the build just before it.
- Claims about kernels use ms per step at a fixed number of rows. Claims in tok/s use the whole prompt set, because a changed kernel can change the text and with it the accepted drafts.

## M1: Measurement

**Question:** with the same prompts on this chip, what is the fastest way to run the model in stock llama.cpp today, and what limits it?

In hand, from single runs: on b13489 Vulkan, steps get 2.7 times slower from 8 to 9 rows, and on b13508 still 2 times. The best draft length depends on the text [[1]](references.md#r1).

1. **Stock Vulkan**, a current build, with draft lengths 0 to 9, 11 and 15, and the repeats that the single runs lack. b13507 and b13508 differ only by the change described in the [design](design/muse-glimmer-1.5-gfx1151.md#5-the-jump-above-8-rows) [[13]](references.md#r13) and show its effect.
2. **Which shader runs.** llama.cpp's timing log shows operation and shape, but not the shader or tile. That needs a debug build or the driver's pipeline statistics. Such runs are not used for speed. **Done** for Vulkan on 2026-12-25: [design](design/muse-glimmer-1.5-gfx1151.md#5-the-jump-above-8-rows).
3. **Stock HIP**, same tag, same draft lengths. Log every BLAS call. **First pass done** on 2026-12-25: [results](../results/2026-12-25-hip-baseline/README.md). The drafter calls rocBLAS once per draft. Five repeats from two sessions and 108K are open.
4. **Other engines (reported numbers and source study):** running Gufo, Loom, libosmos and other engines is outside the scope of this project's measurements. Use their published numbers, marked as reported with their hardware, and read their MIT source (including Gufo, libosmos and the two llama.cpp forks for this chip [[28]](references.md#r28) [[29]](references.md#r29)) as examples of designs that probably work.
5. **Optional:** a Strix Halo. **First pass with HIP done** on 2026-12-25: [results](../results/2026-12-25-radeon-8060s/README.md). Vulkan is open there.

**Method.** Fixed public prompts, at least three each for code, reasoning and prose, one set for choosing settings and another for the result. Contexts of 2K and 32K, and 108K for the best setting of each backend. Temperature 0, seed 1; the winners again with the recommended sampling. Fix the date in the prompt: the chat template inserts today's, so a series that crosses midnight changes its replies. The template accepts a fixed `current_date`. Record that date, file hashes, KV types, power profile, clocks and package power. Time drafting and verification separately, from the start of one draft to the start of the next.

**Pass:**

- Medians of five repeats per setting, from two sessions, agree within 3%. Today's single runs do not (4% at 8 rows). If they still differ, fix the method first.
- Both stock backends (Vulkan and HIP) are measured, or the reason why not is recorded; published numbers from other engines are recorded as reported, with their hardware.
- Prompts, runner, raw results and a report are published, including settings that lost. A draft length is recommended only if it meets a gain of 10% over the default of 3, without a regression.

### The decision, once per track

"Gap" is a reported number from another engine (with its hardware) / our own measured stock baseline on that backend (at its best draft length) - 1, or the headroom shown by our own kernel and step timings. Reported numbers come from other hardware, prompts, weight files and output lengths, so the gap is only a reference for where to look. It does not justify a port by itself.

| Decision | Evidence that would lead to it |
| --- | --- |
| **Use upstream as it is** | A stock build passes the track's gates against the build before the fix. A gap below 10% justifies recommending stock, but does not close the track |
| **Contribute upstream** | A profile shows a cause in stock code that affects other models too, such as tile size, K-split or the choice of path, and a small patch closes at least half of the gap |
| **Port with attribution** | A gap of 15% or more (from a reported number against our measured stock baseline) that our own profile traces to matrix products, not drafting or the server; and MIT source (or another compatible licence) read as an example of a design that probably works and fits the [boundary](architecture.md#boundary-to-llamacpp-and-ggml). Gufo's kernels are HIP; the two forks carry Vulkan tuning |
| **Build our own** | A gap of 15% or more (from a reported number against our measured stock baseline), or a small benchmark of our own that shows as much headroom, and written reasons why the options above cannot close it |

A gap of 10 to 15%, or unclear evidence, means the smallest step first: a small upstream change.

## V1: First Vulkan release

**Target:** a 16-row step at 2K context that costs about what an 8-row step costs today, at most 110 ms from draft to draft on Gorgon Halo. This is a direction, not a gate. It may be out of reach for a small fix. b13508 needs about 216 ms. The slope from 4 to 8 rows, carried on to 16, would give 131 to 145 ms (projected), which would still be a useful gain.

**Where it stands, 2026-12-25.** The [prototype](../results/2026-12-25-vulkan-prototype/README.md) takes [112 to 115 ms at 2K](../results/2026-12-25-vulkan-prototype/README.md#long-prompts), so the target of 110 ms is just missed. It takes 106.7 ms on a short prompt and 125 to 128 ms at 30K. At 11 drafts it was 16% faster on 12 new prompts than the better of stock at 6 and 7 for each prompt (12 to 24%), and 14% with the 9 prompts used to choose the draft lengths (9 to 21%). A gain of 25% on code, our own aim for the prototype, is **not** shown: at 15 drafts 17% on 6 new prompts (3 to 27%), 18% with the 3 older ones (7 to 32%).

Still open for the release:

- the speed rules above: ten pairs per prompt, more than two prompts each at 2K and 32K, and enough prose to judge a regression, since single prose prompts ranged from -45 to +56%;
- the [correctness list](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) in full: a reference outside llama.cpp, 32K, and a decision on the recorded failure at 9 rows;
- the archive, and tests through Lemonade and with a second model;
- a build on a newer llama.cpp tag, compared with the upstream change in b13508.

**Pass:**

- a gain of 10% over the control, without a regression;
- the [correctness list](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness);
- the full [release gate](architecture.md#release-gate), including Lemonade, on the exact file that users download.

**Release:** a `llama-server` archive with our patch, which is also offered upstream. An unchanged upstream build may be the release file instead; then we link it with its digest and publish our test record and settings. V1 closes only when all points above have passed. A recommendation alone leaves it open.

**Pause** an approach if two designs each gain less than 10% at 16 rows for the largest FFN matrix and less than 5% in the server. Publish what was tried. The track stays open for another approach.

## V2: The rest of Vulkan

General improvements, so upstream is the preferred home. Each needs its own baseline and is dropped if it misses its number.

| Item | Why | Keep if |
| --- | --- | --- |
| Prompt reading | 372 tok/s measured at 2K; other engines report 578 to 912 on Strix Halo, in other setups | A gain of 25% at 2K and 32K |
| Other models with long drafts | The jump was first reported with other models [[12]](references.md#r12) | A gain of 10% at 9 to 16 rows on two other models, no regression |
| Other RDNA 3 and 3.5 chips, if easy | Shared code | The same patch passes correctness on that chip, tested by someone who has it. No tuning per chip |

## H1: One fast HIP width

**Target:** as in V1. On this chip a HIP kernel in another engine has come close to it: 70 ms for 16 rows plus 11 ms for the draft (reported [[17]](references.md#r17)).

It starts from stock HIP, which already has a matrix kernel for 3 to 16 rows [[11]](references.md#r11), the [design notes](design/muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel), and the [HIP 16-row FFN kernel note](design/hip-16-row-ffn-kernel.md).

**State, 2026-12-25:** a [small patch](../patches/hip/README.md) of that kernel, without converted weights, took 97.2 ms for 16 rows instead of 115.7 on one short prompt, with output identical to stock. That is a [quick sample](../results/2026-12-25-hip-small-patch/README.md): one session, three code prompts, one pass. The pass below needs the full test. A kernel with repacked weights has to beat this patch, not only stock.

A [kernel with converted weights](../patches/hip/README.md#the-uniform-kernel-0002-to-0005) did so in [quick samples](../results/2026-12-25-hip-uniform-q4k/README.md): 85.5 ms for 16 rows with both together, against 96.8 for the small patch alone, on the same short prompt. It needs 15.3 GB more GPU memory. **One limit fixed beforehand failed:** whole-model logits at 3 rows, code text, 6 changed greedy tokens against a limit of 5. A follow-up on five new code texts, registered before it ran, passed. H1 has not passed: the full test is open, and so is the cause of the failure.

**Prompt reading on HIP, 2026-12-25:** two [prototypes](../results/2026-12-25-hip-prompt-reading/README.md), off by default, belong to no milestone yet. A [wide kernel](../patches/hip/README.md#the-wide-kernel-0006-to-0008) for 17 to 512 rows reads 28% faster at 2K, 25% at 20K and 18% at 60K. A [fusion](../patches/hip/README.md#the-fusion-fuse-glu) of stock's products saves 2.6 to 2.9%. They do not add up. On a [Radeon 8060S](../results/2026-12-25-radeon-8060s/README.md) the wide kernel gained 25, 25 and 18%. A [fusion inside it](../results/2026-12-26-hip-wide-fusion/README.md) reads 3 to 4% faster still. Open: a full test, the cause of the higher mean KL, and attention at depth, which is 30% of a batch at 60K.

**Pass:** a gain of 10% over the control, without a regression, and the correctness list. The last includes repeated batched runs in normal asynchronous mode: strix-llama.cpp reports badly wrong output from batched HIP inference on `gfx1151` unless `HIP_LAUNCH_BLOCKING=1` is set [[28]](references.md#r28). With b13489 and ROCm 10.2.0 it did [not occur in our checks](../results/2026-12-25-hip-baseline/README.md#launch-blocking-and-hip-graphs), which did not include several server slots.

**Pause** as in V1.

Vulkan ships first. HIP work up to a finished release candidate does not wait for it.

## H2: First HIP release

Build and packaging are described in the [architecture](architecture.md#hip-build).

**Pass:**

- the full [release gate](architecture.md#release-gate), including Lemonade, the BLAS fallback, the soak test and the injected stall;
- a published comparison with our best Vulkan result. If HIP is slower, the release says so and is not the recommended default;
- someone who did not write it installs it from the README and reproduces the gain with the self-test.

**Hold** the release, and try another packaging, if the build does not reliably load its own ROCm libraries under Lemonade. **Hold** it also if the soak test shows a single real stall. The stall is an open bug below llama.cpp, so this can hold HIP until AMD fixes it or a way to avoid it is found.

## L1: Container and Lemonade backend

**Pass:** the container is within 2% of the archive's speed; the Lemonade proposal is approved and merged; moving to a new llama.cpp tag takes less than a day.

**Stop** if the proposal is declined. The archives and the container remain.

## Later experiments

Each needs a release first and its own baseline.

| Experiment | Worth doing if | Keep if |
| --- | --- | --- |
| Denser weights: 133 or 136 instead of 144 bytes per block | Time still follows bytes | A gain of 3%, and loading takes less than twice as long |
| HIP archive without BLAS | A log shows that no supported model calls it, or a tested replacement exists for each operation | The BLAS fallback test still passes, and the archive shrinks by at least 100 MiB unpacked |
| Draft length that follows the text | M1 confirms different best lengths; strix-llama.cpp has one version [[28]](references.md#r28) | A gain of 5% on the mixed set, no regression |
| Draft tree in 16 rows | Replayed drafts show at least 10% more accepted tokens than a chain | A gain of 8% over the best chain |
| Attention at long context | More than 25% of a step at 108K | A gain of 5% at 108K, no regression at 2K |

Trees of 32 rows wait until replays show that they pay: in Gufo's E25, 32 rows cost 23% more than 16 [[18]](references.md#r18).

### Several slots

**State, 2026-12-26:** a [server patch](../patches/server/README.md) runs the drafter once for all slots. With separate KV streams, stock runs it once per drafting slot. In [quick samples](../results/2026-12-25-draft-kv-unified/README.md) with two passes per setting, 4 slots gave 13.0% more tok/s with 7 drafts and short prompts. With 15 drafts and long contexts no gain is shown. It is off by default and belongs to no milestone. Two more patches, for the [draft length and for gaps between busy slots](../results/2026-12-25-server-slots/README.md), are off by default too.

With all of them, [four agents with finished plans](../results/2026-12-26-planned-tasks/README.md) passed every test in every run on two machines. Four at once took 14.5 and 13.2 minutes on a Radeon 8060S, 12.3 and 10.6 in single runs with 7 drafts for four, and for three and four, busy slots, and 17.6 before the wide kernel and the two later server patches, with few runs and much chance in the thinking.

**Before anything is built on it:**

- remove the effect of a neighbour's prompt on HIP, or keep it documented as a limit. A [replay](../results/2026-12-25-draft-kv-unified/README.md#replay-of-the-attention-call) shows that with flash attention the sign of a masked value is enough to change a result. Which instruction does it is open;
- measure it with repeats, against stock and separate drafter passes, over a longer time, and on Vulkan. In two single runs with agents, 7 drafts instead of 3 for four busy slots gave 151 and 158 instead of about 110 tok/s while all four wrote;
- test cancelled requests, prompt reuse and failures in that setting.
