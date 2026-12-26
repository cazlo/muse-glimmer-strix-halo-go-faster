# One drafter pass for all slots, quick samples, 2026-12-25

**Two passes per setting, one session, one machine. The speed tests used code prompts only.** They show what the [server patch](../../patches/server/README.md) does here.

We set an explicit slot count and used separate target streams. In this configuration stock DFlash runs once per drafting slot. The off-by-default switch `--spec-draft-kv-unified` (also `LLAMA_ARG_SPEC_DRAFT_KV_UNIFIED`) joins the drafter and leaves the target setting unchanged. Automatic slot selection already enables unified KV in b13489. **To keep separate streams, set `--parallel N` explicitly with `--no-kv-unified` and leave the draft switch and its environment variable unset. Isolation between requests has not been established.** See [Neighbours](#neighbours).

Use this experiment only for trusted concurrent work. Seven drafts is the best-supported starting point in two passes per setting on one machine. We claim no gain at fifteen drafts with long contexts. Speed builds of the patch included two disabled test patches. Real agents and sustained throughput remain untested.

Does one drafter pass for all slots make the server faster, and do the slots stay independent?

- **Faster with 7 drafts.** At 4 slots 13.0% more tok/s with short prompts and 9.6% with 50,666 tokens of context per slot.
- **With 15 drafts only with short prompts:** 7.0% at 4 slots. With long contexts the two passes disagree, -8.7% and +8.4%, so we claim no gain.
- **One slot is unchanged,** in speed and reply.
- **Not independent to the last bit on HIP.** Another slot's prompt changed a draft. The changes follow the signs of masked values. In a [replay](#replay-of-the-attention-call) with flash attention the sign alone was enough. The instruction is not identified.

## Setup

Machine and model files as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup): Gorgon Halo, Radeon 8065S, 192 GB, llama.cpp b13489, ROCm 10.2.0. Power profile `throughput-performance` of `tuned`, all runs from one boot. Temperature 0, seed 1, prompt date 2026-12-25, `cache_prompt` false and `--cache-ram 0` for the short prompts. A new server start for every setting and pass. Separate and joined ran one right after the other, in the opposite order in the second pass.

| Name in the files | Meaning |
| --- | --- |
| `separate` | The patched build with the switch off: one drafter pass per slot |
| `joined` | The same build with `--spec-draft-kv-unified` |
| `stock` | HIP kernels of b13489 |
| `packed` | [Our kernels](../../patches/hip/README.md), `GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1`. `libggml-hip.so` has the hash of the [published candidate rc2](../2026-12-25-hip-uniform-q4k/README.md#setup) |

**The build also contained two test-only patches, compiled in and switched off:** a log of every batch, and a log of drafts with checksums and a failure on purpose. They are not published.

The summary script (`summary.py`) computes the speed and neighbour tables. The sign script (`attention-signs.py`) checks the attention comparisons. The checks table summarizes saved test outcomes.

## Speed

### Short prompts

The prompts `code-py`, `new-code-sql`, `new-code-rust-fix` and `new-code-go` of [`bench/`](../../bench/README.md), one per slot, sent together. At most 800 tokens per answer, 16,384 tokens of context per slot. **Tok/s is all tokens of a round over the time from the first request to the last answer.** Values are means of two passes. All 96 answers arrived. [`short-prompts.jsonl`](short-prompts.jsonl).

| Slots | Drafts | Kernels | Separate, tok/s | Joined, tok/s | Change | Per pass | ms per step | Tokens per step |
| ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| 4 | 7 | `packed` | 92.69 | 104.73 | **+13.0%** | +11.1%, +14.9% | 178.2 to 154.8 | 4.866, 4.857 |
| 4 | 15 | `packed` | 84.25 | 90.15 | **+7.0%** | +6.9%, +7.2% | 241.3 to 226.1 | 5.983, 6.029 |
| 4 | 7 | `stock` | 80.77 | 95.88 | +18.7% | +23.5%, +14.2% | 195.8 to 161.8 | 4.778, 4.771 |
| 4 | 15 | `stock` | 76.12 | 83.27 | +9.4% | +9.4%, +9.4% | 263.9 to 235.5 | 5.990, 6.018 |
| 2 | 7 | `packed` | 87.42 | 95.66 | +9.4% | +11.2%, +7.7% | 96.5 to 86.1 | 4.734, 4.720 |
| 2 | 15 | `packed` | 72.56 | 75.99 | +4.7% | +0.4%, +9.4% | 149.6 to 148.1 | 6.061, 6.250 |
| 2 | 7 | `stock` | 68.10 | 74.41 | +9.3% | +9.2%, +9.3% | 129.4 to 116.0 | 4.957, 4.947 |
| 2 | 15 | `stock` | 69.78 | 73.20 | +4.9% | +3.7%, +6.1% | 159.5 to 148.8 | 6.226, 6.262 |

- **The replies differ** between separate and joined in most cases (same reply in 8 of 48 pairs), so tok/s also contains another number of tokens per step.
- At 2 slots, 15 drafts and `packed`, the step got only 1.0% shorter. Most of that gain is accepted drafts, so do not count on it.
- Some answers ended before 800 tokens. Towards the end of a round fewer slots are busy.

### Long contexts

4 slots, `packed`, 50,666 tokens of llama.cpp source per slot, the same text in every slot, four different tasks, exactly 400 tokens per answer. The context was read once, saved, and restored into every slot, so reading is not timed. [`long-contexts.jsonl`](long-contexts.jsonl).

| Drafts | Separate, tok/s | Joined, tok/s | Change | Per pass | ms per step | Tokens per step |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 7 | 74.68 | 81.82 | **+9.6%** | +11.5%, +7.3% | 202.9 to 179.1 | 4.324, 4.432 |
| 15 | 59.07 | 58.61 | **-0.8%** | -8.7%, +8.4% | 290.1 to 278.4 | 5.000, 4.776 |

Counted from the moment when all slots write, the changes are +10.0% and -0.8%. **We claim no gain at 15 drafts with long contexts.** The step was 4.0% shorter, but the accepted drafts moved more than that from pass to pass.

### One busy slot

15 drafts, `packed`, one prompt, four runs each. [`one-busy-slot.jsonl`](one-busy-slot.jsonl).

| Server | Build | ms per step | Reply |
| --- | --- | ---: | --- |
| 1 slot | without the patch, without the test-only patches | 84.44 | the same in all |
| 1 slot | with the patch, switch off | 84.47 | the same |
| 1 slot | with the patch, switch on (no effect by design) | 84.47 | the same |
| 4 slots, 1 busy | switch off | 84.47 | two different ones |
| 4 slots, 1 busy | switch on | 84.47 | the same as with 1 slot |

## Neighbours

**Test:** a fixed prompt of 210 tokens in one slot, another prompt of 210 tokens in a second slot, both in one request, and a third slot that is idle. The neighbour's text was one of four. Each case had a new server, so shapes and cell positions were the same and only the neighbour's tokens differed. [`neighbour-drafts.jsonl`](neighbour-drafts.jsonl).

| Different first drafts beside four neighbours | Prompt 0 | Prompt 1 | Prompt 2 |
| --- | ---: | ---: | ---: |
| HIP, `packed`, joined | 1 | 1 | **2** |
| HIP, `stock`, joined | 1 | 1 | **2** |
| HIP, `packed`, separate | 1 | 1 | 1 |
| Vulkan, stock, joined | 1 | 1 | 1 |

For prompt 2, proposal six was the first difference in the initial draft block on both joined HIP builds.

**Scores.** For prompt 2 the drafter's score of one token at the first position was 47.606, 47.644, 47.618 and 47.587 beside the four neighbours (HIP, `packed`, joined). With the same neighbour in four server starts it was the same to all printed digits, and so it was with separate streams beside four neighbours. It also changed with stock kernels and with flash attention off. On the CPU backend it was the same in the three runs that printed it; the fourth run printed other tokens. On Vulkan the scores were not recorded. [`neighbour-scores.jsonl`](neighbour-scores.jsonl).

**Where it starts.** In a debug build that computes one operation at a time, the first one with other values is the drafter's first attention. We saved that call for the four neighbours (stock kernels, flash attention, 32 queries, 768 cells). For the first slot the queries, the mask, and the keys and values of all visible cells are the same bits in all four ([`attention-inputs.jsonl`](attention-inputs.jsonl)). The results are not: between two of the runs 1,216 of 65,536 values differ (1.86%), by at most 0.0014. The largest error of all four against a calculation in FP64 is 0.0055446.

**What the changes follow.** Six masked cells share an aligned pair with a visible one (cell number XOR 1). `attention-signs.py` compares the signs of the values in these cells, over the six pairs of runs:

- All 6,717 changed outputs have a sign change in such a cell, in the same direction.
- Where exactly one of these signs changed, 1,281 of 1,281 changed outputs follow its direction.
- Where none changed, none of 51,584 outputs changed, although the size of the values did.
- With other partners (XOR 2, XOR 4), 35 and 295 changes are left unexplained.

Many sign changes have no effect. The pairs of runs share data, so these are not independent trials.

### Replay of the attention call

On the same machine, a standalone driver replayed one layer-0 attention call with four sets of inputs saved for four neighbours. It ran 46 cases on each of three paths on HIP and CPU, without loading a model into the driver. With HIP flash attention, both unmodified replays of each input matched the entire saved output bit for bit. The changes below count only the first slot’s 65,536 outputs. The two test sites were V[307, 7, 24] and V[520, 4, 117], indexed by cell, KV head and component. All outcomes: [`replay.json`](replay.json).

**With flash attention, stock HIP kernels.** Two masked values were changed one at a time, each next to a visible cell:

| Change to one masked value | First site | Second site |
| --- | --- | --- |
| Only the sign bit flipped | 16 results change | 5 results change |
| Negative values at the four tested magnitudes and −0 | the same 16, the same bits | the same 5, the same bits |
| Positive values at the four tested magnitudes and +0 | none | none |

**With HIP flash attention, flipping only the sign bit at either site changed the first slot’s result.** At each site all tested values of the same sign gave identical first-slot outputs. We tested ±0 and both signs of 2⁻²⁴, 0.0001, 0.5 and 12 converted to FP16. Even +0 and −0 gave different results.

Controls changed one sign at V[308, 7, 24], all signs of V in cells 320 and 321, or all signs of K in cell 307. None changed a first-slot output. Setting the visible V[306, 7, 24] to 8 raised output [8, 30, 24] by 4.667 (FP64 prediction 4.668).

- Probes with ones give every masked cell an effective weight of zero.
- With all masked values at +0 the slot gets the same bits beside all four neighbours. That is a candidate for a fix, tested for this one slot only.

**Without flash attention, both HIP layouts failed the visible-weight control.** In each layout 35 of 115,712 visible probe results exceeded the 0.01 absolute error limit against FP64. The maximum error was 0.0180154. Of those 35, 34 already exceeded the limit in the saved softmax weights before the value product. One crossed it afterwards, and one other entry moved below it. The largest difference between probes and saved weights was 0.000244140625.

**Exploratory observations after that failure.** The two V layouts gave identical outputs. Compared with neighbour 0, neighbours 1, 2 and 3 changed 28, 21 and 19 of the first slot’s 65,536 outputs respectively. Across all six pairs the range was 19–33, with a maximum absolute change of 0.0009765625. All 154 pairwise differences at [45 distinct coordinates](replay-without-flash-attention.jsonl) followed the sign pattern. We tested isolated sign flips at both flash-selected sites. Neither flip changed the first slot, and the four original inputs agreed at those coordinates too. We did not test a sign flip at a site that responded to a neighbour without flash attention. The cause on this path remains open.

**CPU.** On all three paths the four unmodified inputs gave bit-identical first-slot outputs. Neither isolated sign flip changed them.

**What this does not show.** It covers one saved call of one layer. It does not name the instruction: the weights inside the kernel were not recorded, and no single instruction was tested. It does not show how often drafts change, whether information can be recovered across requests, or that independent requests are safe together. A user [reported a similar sign effect in gfx1151 WMMA instructions](https://github.com/ROCm/TheRock/issues/10702) on a Radeon 8060S ([[59]](../../docs/references.md#r59)). Our result fits that report.

## Checks

[`checks.json`](checks.json). They support what they say and no more. None of them shows isolation.

| Check | Result |
| --- | --- |
| Refused settings | 6 of 6 stop at start with a message: a second drafter type, `--cache-reuse`, `--context-shift`, 79 rows for 5 slots at 15 drafts (two ways), a huge number of drafts |
| One pass | 5 slots at 15 drafts with `-ub 80`: one pass of 80 rows, never split. With a wait after every pass 41.4 ms, against 12.2 ms for each of five separate ones |
| Secret words | Every slot had to use its own word, 2 and 5 slots on HIP and 3 on Vulkan. No foreign-word token pair was detected in the logged drafts and no foreign word was found in the answers |
| Slot reused beside a running copy | Two answers from one prompt share cells. One ended, its slot got a new request with `n_cache_reuse`, the other went on. Separate streams shifted the cache once. Joined refused it, and the other answer kept all 500 tokens |
| Failure on purpose | We forced one single-slot injection failure and one joined injection failure in separate tests. In each test all three running requests failed and the next two rounds completed. A failed noise decode was not tested |
| Cancelled requests | 2 of 4 slots cancelled, two more rounds, prompt cache off and on: all other answers arrived |
| Full slots | Three 1,024-token slots ran twice. Four answers ended by length and two by stop |
| Saved slot | Restored into another slot, 66 steps for 300 tokens as in the original. **Equal steps hide changed text:** only the first 115 tokens are the same. With separate streams it was also 115. Without checkpoints all 300 are the same in both |
| Shortened prompt | 4,296 tokens cached, cut to 3,950 after another slot had read 3,072. Reused and fresh took 63 and 62 steps with the same text. Without checkpoints 51 and 52 steps, but only the first 18 tokens are the same; with separate streams all 300 were |

Vulkan was run for the function only, not for speed. The checks ran on builds with the same server patch and the same kernels; the test-only patches changed between some of them.

## Not covered

- Real agents, more than two passes, a second day, more than 5 slots, speed with 5 slots, speed on non-code workloads.
- Speed on Vulkan, long contexts with stock kernels, more than 50,666 tokens per slot.
- The build with the switch off against a build without the patch at 2 and 4 slots.
- Whether one request can learn something about another through the effect above.
- Images, a soak test, and the open [queue hang](../../docs/references.md#r44). No run here hung.
- The runner is not published. It starts the server, sends the prompts at the same moment and reads the streamed answers.

The program for the replay is not published. `attention-signs.py` needs numpy. `attention-check.npz` holds what it needs of the four saved calls, not the whole tensors.
