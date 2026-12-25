# Roadmap

Status: 2026-12-24. M0 is this set of documents.

The project has two planned tracks. Both are meant to ship:

- **Vulkan, first.** It needs no ROCm install, and the known problem may have a small fix.
- **HIP, second.** It is planned whatever the Vulkan track achieves. It gives the most control over the chip, and the fastest published results we found for this model on this chip use it.

What is **not** decided is how each track gets its speed: by contributing upstream, by porting existing code with attribution, or by writing our own. [M1](#m1-measurement) supplies the evidence, and each track decides for itself. No track releases anything that misses its gates.

Numbers in "pass" and "stop" are thresholds chosen for this project, not measurements. How they relate to today's results is in the [design](design/muse-glimmer-1.5-gfx1151.md#4-performance-model).

| Milestone | Track | Depends on |
| --- | --- | --- |
| [M1: measurement and decisions](#m1-measurement) | both | |
| [V1: fast wide verification](#v1-fast-wide-verification) | Vulkan | M1, steps 1 and 2 |
| [V2: the rest of Vulkan](#v2-the-rest-of-vulkan) | Vulkan | V1 |
| [H1: one fast HIP width](#h1-one-fast-hip-width) | HIP | M1 |
| [H2: HIP release](#h2-hip-release) | HIP | H1 |
| [L1: container and Lemonade backend](#l1-container-and-lemonade-backend) | both | a release with users |
| [Further experiments](#further-experiments) | both | a release |

## M1: Measurement

**Question:** on this chip, with the same prompts, what is the fastest way to run Muse Glimmer 1.5 today, and what limits it?

First result, already in hand: on b13489 Vulkan, 7 drafts are best for one coding prompt (59.8 tok/s), and steps get 2.7 times slower above 8 rows [[1]](references.md#r1).

### Steps, in order

1. **Stock Vulkan, b13489 and a build from b13508 on.** Draft lengths 0, 3, 5, 7, 8, 9, 11 and 15. Eight drafts are 9 rows and show where the jump starts. b13508 is the first build with narrow tiles for the path suspected here [[13]](references.md#r13). A first run of it is under way; its results go into the [design](design/muse-glimmer-1.5-gfx1151.md#b13508).
2. **Which path runs.** Short extra runs with llama.cpp's Vulkan timing log at 8, 9 and 16 rows. The log slows the run, so its speeds are not used.
3. **Stock HIP, the same tag as the newer Vulkan build.** The same draft lengths.
4. **Gufo with the Muse Glimmer extension**, then **the Loom package**. The same prompts, their own weight files and their recommended settings, noted as such.
5. **The two Strix Halo forks of llama.cpp**, if they run this model: strix-llama.cpp [[28]](references.md#r28) and NathanW's Vulkan fork [[29]](references.md#r29). Both install through Lemonade.
6. **Optional:** the same on a Strix Halo.

The Vulkan track may start after step 2. It does not wait for the rest.

### Method

- One machine, one power profile, one request at a time, 512 new tokens, the prompt cache off, the model warmed up.
- At least three prompts each for code, reasoning and prose, public and fixed. One set for choosing settings, another for the result.
- Contexts of 2K and 32K for all; 108K for the best setting of each engine.
- Temperature 0 and seed 1. The winners again with the model's recommended sampling.
- Record tokens per step, ms per step, accepted drafts, prompt speed, output length, memory, clocks and package power. Check that every engine received the same prompt and reasoning effort.
- For the final comparison: ten paired runs per prompt in alternating order, medians, and a 95% interval from resampling the pairs.

### Pass

- Step times of a repeated session agree within 3% per setting. If they do not, fix the method first; no decision is made on noisy data.
- Stock Vulkan, stock HIP, Gufo and Loom are measured, or the reason why one could not run is recorded.
- Prompts, runner, raw results and a report are published.
- A tuned profile is published if it beats the default of 3 drafts by at least 10% as a paired median, with the interval above zero and no prompt group more than 5% slower. Otherwise the report says that no better setting was found.

### The decision, once per track

"Best stock" is the fastest draft length of stock llama.cpp on that track's backend. "Gap" is how much faster the best other engine is on the same prompts, as a paired median over code and reasoning.

| Decision | Evidence that would lead to it |
| --- | --- |
| **Publish a tuned profile, no code** | The gap is below 10%, or a newer stock build already reaches the track's goal. The release is then a pinned upstream build and its settings. |
| **Contribute upstream** | The timing log or a profile shows a cause in stock code that affects other models too, such as tile size, the K-split or the choice of path, and a small patch closes at least half of the gap. |
| **Port with attribution** | The gap is 15% or more, comes mainly from matrix products and not from drafting or the server, and a kernel under a compatible licence fits behind the [boundary](architecture.md#boundary-to-llamacpp-and-ggml) without changes to llama.cpp's core. |
| **Build our own** | The gap is 15% or more, or a small benchmark shows that much headroom, and neither of the two options above can close it for reasons that are written down. |

Decisions can be combined, for example a patch in our release now and the same patch upstream. If the evidence is mixed, the smaller step wins. Porting is possible on both tracks: Gufo's kernels are HIP, and two MIT forks of llama.cpp carry Vulkan tuning for this chip [[28]](references.md#r28) [[29]](references.md#r29).

## V1: Fast wide verification

**Goal:** on Vulkan, a 16-row step that costs about what an 8-row step costs today.

**Pass**, at 2K context, on Gorgon Halo:

- at most 110 ms from draft to draft with 15 drafts (measured on b13489: 292 ms at 16 rows, 108 ms at 8);
- at least 10% faster than b13489 at its best draft length, as a paired median, interval above zero;
- no more than 2% slower than the stock build it is based on, at 1 to 8 rows and for prompt reading;
- the [correctness list](design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness) of the design;
- for a release with our own code, the full [release gate](architecture.md#release-gate).

**Release:** whichever is smallest: a profile for an upstream build, or our build with a patch that is also offered upstream.

**Stop** changing this path if two different designs are each less than 10% faster than best stock at 16 rows for the largest FFN matrix, or if the whole server gains less than 5%. Publish the best stock profile and what was tried.

## V2: The rest of Vulkan

Other things that are slow on the same backend. Each item needs its own baseline and is dropped if it misses its number.

| Item | Why | Keep if |
| --- | --- | --- |
| Prompt reading | 372 tok/s measured at 2K. Reported on Strix Halo by engines with their own kernels: 600 to 793. Not the same setup | At least 25% faster at 2K and at 32K |
| Other models with wide drafts | The jump above 8 rows was first reported with other models [[12]](references.md#r12) | At least 10% faster at 9 to 16 rows on two other models, and none slower by more than 2% |
| Other RDNA 3 and 3.5 chips, if it is easy | The code path is shared | The same patch passes correctness on that chip, tested by someone who has it. No tuning per chip |

These are general improvements, so upstream is the preferred home for all of them.

## H1: One fast HIP width

**Goal:** the same as V1, on HIP: 16 rows at the cost of 8 today.

It starts from measured stock HIP, which already has a matrix kernel for 3 to 16 rows [[11]](references.md#r11), and from the [design notes](design/muse-glimmer-1.5-gfx1151.md#design-notes-for-a-new-or-ported-kernel).

**Pass**, at 2K context, on Gorgon Halo:

- at most 110 ms from draft to draft with 15 drafts;
- at least 10% faster than stock HIP at its best draft length, as a paired median, interval above zero;
- no more than 2% slower than stock HIP at 1 to 8 rows and for prompt reading;
- the correctness list of the design, including repeated batched runs without `HIP_LAUNCH_BLOCKING`. strix-llama.cpp reports badly wrong output from batched HIP inference on `gfx1151` unless that variable is set [[28]](references.md#r28); whether stock b13489 or later is affected is not known.

**Pause and report** if, after two different designs, the kernel for the largest FFN matrix is less than 10% faster at 16 rows than the best stock HIP kernel, or the whole server gains less than 5%. The track then goes on only with a new idea that a small benchmark supports.

## H2: HIP release

<a id="hip-build"></a>**To be decided:** ROCm version, base image, build recipe, and whether the ROCm libraries travel inside the archive. This is being researched separately and will be settled here before H2 starts.

**Pass:**

- the full [release gate](architecture.md#release-gate);
- the report compares it with our best Vulkan release on the same prompts. If HIP is slower, the release says so and does not become the recommended default;
- a person who did not write it installs it from the README alone and reproduces the gain over stock HIP with the self-test.

**Stop** this form of delivery if the build cannot be made to load the right ROCm libraries reliably under Lemonade. Go to the container directly.

## L1: Container and Lemonade backend

*After a release of either track has users who report results.*

**Pass:** the container is within 2% of the release asset's speed; the Lemonade proposal is approved and merged; an update to a new llama.cpp tag takes less than a day of work.

**Stop** if the proposal is declined. The release assets and the container remain.

## Further experiments

*Independent of each other, on either track. Each needs its own baseline, and each is dropped if it misses its number.*

| Experiment | Worth doing if | Keep if |
| --- | --- | --- |
| Denser weights (133 or 136 instead of 144 bytes per block) | Time still follows bytes after V1 or H1 | At least 3% faster overall, and loading stays under twice as long |
| Draft tree in 16 rows | Replaying recorded drafts shows at least 10% more accepted tokens than a chain with the same number of rows | At least 8% faster than the chain of the best length |
| Shorter drafts when the text or the context calls for it (strix-llama.cpp has one version of this [[28]](references.md#r28)) | M1 shows different best lengths for code and prose, or for 2K and 108K | At least 5% faster on the mixed set, no group slower by more than 2% |
| Attention at long context | Profiling at 108K shows attention above 25% of a step | At least 5% faster at 108K, nothing slower at 2K |
| Prompt reading on HIP | M1 shows a gap to Gufo or Loom on the same prompts | At least 25% faster at 2K and at 32K |

Trees of 32 rows are not planned: with the best published kernel, 32 rows cost 23% more than 16 ([[18]](references.md#r18), E25).
