# Four planned tasks with real agents, 2026-12-25 and 26

**Twelve runs on two machines, and only one setting ran twice.** Coding agents carried out four finished implementation plans, four, two or one at a time, on `llama-server` with our HIP kernels. **Every run passed all four tasks and all 40 hidden tests.**

| Four tasks on the Radeon 8060S | Minutes | Thinking tokens |
| --- | --- | --- |
| 4 agents at once, before | 17.6 (one run) | 16,849 |
| 4 agents at once, all patches | **14.5, 13.2** (two runs) | 18,958, 14,445 |
| the same with 7 drafts instead of 3 for four busy slots | **12.3** (one run) | 15,955 |
| the same with 7 drafts for three and for four | **10.6** (one run) | 9,835 |

- **Do not read single minutes as a gain.** The two runs with all patches had the same build, settings and seeds, and differ by 1.3 minutes. One agent thought for 8,042 tokens in one and 2,789 in the other. [Chance](#chance-in-the-thinking).
- **What does not depend on chance:** reading takes 20 to 23% less time per token, and steps with an idle slot between busy ones take 110 to 113 ms instead of 174 to 183. A step with four busy slots and 3 drafts takes as long as before.
- **7 drafts look better than 3 for four busy slots, and for three:** 151 and 158 against 107 to 111 tok/s while all four write, 136 against 90 to 104 while three do. These are single runs. **The fastest run also had the shortest thinking of all,** 43% below the average of the others, so 10.6 minutes flatters it.
- **All of these are prototypes,** off by default. Isolation between requests is not established for the joined drafter, which every run used.

`python3 tables.py` computes the tables from the files in this folder.

## What ran

**Tasks.** A small SQL database in pure Python, written for this test (about 5,400 lines, not published), and four [plans](tasks/) for it: common table expressions, window functions, savepoints, materialized views. The plans fix every design decision; the agent writes the code and its own tests. This is not a test of designing. Each result had to pass the old tests, the agent's own and 10 hidden ones, in a container without network. The hidden tests are not published. [`tasks.csv`](tasks.csv).

**Agents.** opencode 2.6.4 in containers, one slot each, reasoning effort `high`, sampling as Meta recommends (temperature 1, top-p 0.95, top-k 64), a fixed seed per task, prompt date 2026-12-25. Prompts grew to 42K to 55K tokens. All slots were empty at the start of each group of agents.

**Machines.** Strix Halo, Radeon 8060S, 128 GB, set up as [in its own test](../2026-12-25-radeon-8060s/README.md#setup), 131,072 tokens per slot. Gorgon Halo, Radeon 8065S, 192 GB, as in the [stock HIP baseline](../2026-12-25-hip-baseline/README.md#setup), power profile `throughput-performance`, 524,288 tokens per slot.

| Setting | Kernels | Slots and drafts |
| --- | --- | --- |
| `before` | 3 to 16 rows, [patches 0001 to 0003](../../patches/hip/README.md). Stock reads the prompts | As many slots as agents at once. 3 drafts for four, 7 for two, 15 for one |
| `combined, fusion off` | and the [wide kernel](../../patches/hip/README.md#the-wide-kernel-0006-to-0008) | Always 4 slots, [15, 7, 3, 3 drafts](../../patches/server/README.md) by busy slots, no split at gaps |
| `combined` | and the fusion inside the wide kernel, both switches | the same |
| `combined, 7 drafts for 4` | as `combined` | 15, 7, 3, 7 drafts, at most 32 rows |
| `combined, 7 drafts for 3 and 4` | as `combined` | 15, 7, 7, 7 drafts, at most 32 rows |

All use one drafter pass for all slots and `-b 512 -ub 512`. **There is no run with stock kernels or with separate drafter passes,** so nothing here shows the gain over stock. [How the parts work together](../../patches/README.md) has the command. `combined` ran on a build without the later [fix 0013](../../patches/hip/README.md) for replayed graphs. The builds also held test patches and a batch log, which was on.

## All runs

In the order of the tables. [`runs.csv`](runs.csv), [`requests.csv`](requests.csv).

| GPU, agents | Setting | Runs | Minutes | Tasks passed | Hidden tests | Thinking tokens | Other tokens | Tokens read | Longest pause, s | Peak GPU memory, GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8065S, 4 at once | `before` | **1** | 17.3 | 4 of 4 | 40 of 40 | 17,772 | 35,876 | 146,561 | 7.3 | 60 |
| 8065S, 2 at once | `before` | **1** | 17.0 | 4 of 4 | 40 of 40 | 19,961 | 36,457 | 147,534 | 3.9 | 46 |
| 8065S, 1 at a time | `before` | **1** | 18.7 | 4 of 4 | 40 of 40 | 15,954 | 36,313 | 148,247 |  | 40 |
| 8060S, 4 at once | `before` | **1** | 17.6 | 4 of 4 | 40 of 40 | 16,849 | 36,715 | 148,789 | 7.2 | 40 |
| 8060S, 4 at once | `combined, fusion off` | **1** | 14.9 | 4 of 4 | 40 of 40 | 18,686 | 35,509 | 149,334 | 6.2 | 40 |
| 8060S, 4 at once | `combined`, run 1 | 1 of 2 | 14.5 | 4 of 4 | 40 of 40 | 18,958 | 36,065 | 146,605 | 6.1 | 40 |
| 8060S, 4 at once | `combined`, run 2 | 1 of 2 | 13.2 | 4 of 4 | 40 of 40 | 14,445 | 36,051 | 149,409 | 6.2 | 40 |
| 8060S, 4 at once | `combined, 7 drafts for 4` | **1** | 12.3 | 4 of 4 | 40 of 40 | 15,955 | 35,962 | 147,170 | 3.5 | 40 |
| 8060S, 4 at once | `combined, 7 drafts for 3 and 4` | **1** | 10.6 | 4 of 4 | 40 of 40 | 9,835 | 36,056 | 147,821 | 3.4 | 40 |
| 8060S, 2 at once | `combined, fusion off` | **1** | 16.1 | 4 of 4 | 40 of 40 | 19,362 | 36,031 | 146,870 | 3.4 | 40 |
| 8060S, 1 at a time | `before` | **1** | 21.0 | 4 of 4 | 40 of 40 | 18,509 | 37,322 | 149,698 |  | 35 |
| 8060S, 1 at a time | `combined, fusion off` | **1** | 17.4 | 4 of 4 | 40 of 40 | 13,595 | 36,378 | 151,658 |  | 40 |

- "Longest pause" is the longest wait of a writing agent while another one's prompt was read.
- The memory of the 8065S runs is higher because of the larger contexts.
- With one or two agents at a time the four tasks ran in groups, one after the other.
- No request failed. Before and after every run each slot had to repeat a list of words, and four fixed questions at temperature 0 had to get the same answers after it as before. All did, and no slot named a word of another. That does not show isolation.

## Where the time goes

Seconds, with the number of steps in brackets. A step with prompt rows counts as reading, also if other slots write in it. [`time-by-kind-of-step.csv`](time-by-kind-of-step.csv).

| GPU, agents | Setting | Reading | Reading, ms per token | 4 write | 3 write | 2 write | 1 writes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8065S, 4 at once | `before` | 449 (540) | 3.06 | 323 (2,769) | 89 (487) | 54 (318) | 121 (1,347) |
| 8065S, 2 at once | `before` | 415 (541) | 2.81 |  |  | 443 (4,351) | 161 (1,638) |
| 8065S, 1 at a time | `before` | 375 (558) | 2.53 |  |  |  | 746 (7,280) |
| 8060S, 4 at once | `before` | 458 (551) | 3.08 | 359 (2,921) | 60 (323) | 114 (645) | 63 (649) |
| 8060S, 4 at once | `combined, fusion off` | 365 (532) | 2.45 | 349 (2,805) | 68 (528) | 46 (395) | 64 (579) |
| 8060S, 4 at once | `combined`, run 1 | 350 (520) | 2.38 | 317 (2,581) | 122 (1,040) | 27 (227) | 52 (469) |
| 8060S, 4 at once | `combined`, run 2 | 356 (532) | 2.38 | 379 (3,049) | 41 (293) | 5 (39) | 10 (87) |
| 8060S, 4 at once | `combined, 7 drafts for 4` | 362 (542) | 2.46 | 233 (1,615) | 73 (595) | 6 (52) | 62 (566) |
| 8060S, 4 at once | `combined, 7 drafts for 3 and 4` | 360 (519) | 2.43 | 194 (1,326) | 60 (416) | 9 (61) | 12 (103) |
| 8060S, 2 at once | `combined, fusion off` | 344 (538) | 2.34 |  |  | 441 (4,144) | 179 (1,613) |
| 8060S, 1 at a time | `before` | 380 (567) | 2.54 |  |  |  | 875 (8,278) |
| 8060S, 1 at a time | `combined, fusion off` | 312 (567) | 2.06 |  |  |  | 726 (6,764) |

- **Reading:** with four agents on the 8060S 3.08 ms per token before, 2.45 with the wide kernel, 2.38 in both runs with its fusion and 3 drafts, and 2.46 and 2.43 with 7 drafts, probably because the other slots bring more rows into a reading step. With one agent 2.54 and 2.06. Every run reads nearly the same number of tokens, so this comparison is fair.
- **Steps with gaps:** median time from one step to the next with the same slots, on the 8060S with four agents at once, [`step-times.csv`](step-times.csv):

| Agents writing | `before` | `combined, fusion off` | `combined`, two runs |
| ---: | --- | --- | --- |
| 4 | 122.4 ms, 16 rows | 123.9, 16 rows | 123.2, 124.5, 16 rows |
| 3 | 182.5, 12 rows, two passes | 112.3, 12 rows | 109.9, 113.0, 12 rows |
| 2 | 173.8, 8 rows, two passes | 112.3, 16 rows | 112.8, 110.2, 16 rows |
| 1 | 92.3, 4 rows | 105.9, 16 rows | 106.5, 107.6, 16 rows |

- In `before`, two or three busy slots mostly had an idle one between them; only those steps are in the table. The other columns hold all steps with that number of slots.
- **With 3 drafts for four busy slots nothing got faster while all four write.** That is a third of the time and more.
- In all three columns three busy slots drafted 3 tokens. One drafted 15 in all but the first.
- **7 drafts for four busy slots, two settings, one run each:** a step has 32 rows and takes 145 and 146 ms instead of 122 to 125, and brings more tokens. All four together wrote 150.9 and 158.1 tok/s, against 109.8 before and 107.0, 110.3 and 110.6 with 3 drafts. [`speed-by-agents-writing.csv`](speed-by-agents-writing.csv).
- **7 drafts for three busy slots, one run:** a step has 24 rows and takes 132.5 ms instead of 110 to 113. The three wrote 136.2 tok/s, in 42 seconds. With 3 drafts it was 93.9, 90.7, 103.9 and 89.5.
- **These figures too depend on how much of the text is thinking,** and an [earlier test](../2026-12-25-radeon-8060s/README.md#four-slots) with longer contexts was slower with 7 drafts while thinking. So 7 is worth repeats, not yet a recommendation.

## Chance in the thinking

**The same task with the same seed took between 2,789 and 8,042 thinking tokens** (task 2). Over all four tasks the runs thought for 9,835 to 19,961 tokens, while code and tool calls stayed between 35,509 and 37,322.

- **Why it varies, as far as we know:** the seed fixes the random numbers, not the text. How requests meet in a step changes the number of rows, and with it the kernel and the last bits of a result. Another reading kernel does the same. At temperature 1 one other token then leads to another train of thought. We did not trace a single case.
- **It is concentrated:** a tenth of the requests holds 68 to 80% of the thinking. One long or short one moves the whole run.
- **Thinking is slow:** few drafts are accepted, about 35 tok/s with one agent, against 117 to 126 for code and tool calls.
- **It also decides who finishes when.** In the faster run with all patches the four agents ended within 37 seconds, and in 88% of the steps without reading all four were writing. In the other they ended over 3.2 minutes.

**Example, one agent at a time on the 8060S:** 21.0 minutes before and 17.4 with the reading kernel look like a gain of 3.6. Only 68 seconds of it are reading. The rest is 1,514 fewer steps at the same time per step (103 and 104 ms), because the agents happened to think for 13,595 tokens instead of 18,509.

## Earlier runs with open tasks

On the 8065S, before these. The agents got a description, not a plan. Measured, but the data is not published.

- **Four agents, reasoning effort `xhigh`, temperature 0, 15 drafts, separate drafter passes: none finished.** We stopped them after 34 minutes. All were still planning.
- **Two agents, `high`, temperature 1, 7 drafts: stopped by our limit of 14 minutes,** without an edit.
- **One agent, `high`, 15 drafts: finished in 32 minutes** and passed all 9 hidden tests. More than half of the time was thinking.

These led to finished plans as tasks.

## Not covered

- Stock kernels, separate drafter passes and Vulkan with these tasks.
- Repeats, except for one setting. Two agents on the 8060S in the setting `before`. The combined setting on the 8065S.
- The parts one by one: the draft table and the gap patch were always on together.
- Answer quality beyond these tests. Open tasks with the new patches.
- More than four agents, longer contexts, images, a soak test. The open [queue hang](../../packaging/hip/README.md) is not ruled out; no run here hung.
