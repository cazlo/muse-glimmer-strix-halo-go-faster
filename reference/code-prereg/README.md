# Registered follow-up on code texts, HIP uniform kernel

A test whose texts, row counts, formulas, limits and consequences were fixed before any of its five texts was run. Two diagnostic runs at 3 rows on the original text came before the registration. It follows one failed limit of the [uniform HIP kernel](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005): whole-model logits at 3 rows changed 6 greedy tokens of the code text in [`../texts/`](../texts), and the limit is 5. **This follow-up does not replace that failure.** Result: [pass](../../results/2026-12-25-hip-uniform-q4k/README.md#registered-follow-up-on-new-code-texts).

| File | Content | sha256 |
| --- | --- | --- |
| `prereg.json` | The registration: texts with their hashes, builds, row counts, formulas, limits, what follows from each outcome, and an estimate of what the test can detect | `bd9611444032897fa86bd5aa38217469444b9954a25b0420b4e73ee6d8518043` |
| `run.sh` | Runs the parts in the registered order under [`bench/watch.py`](../../bench/watch.py) | `fa3dc67ce874899037d3cadd56b8d15beabca0aa44c19d8fc3bf2bc484440cde` |
| `extract_perpos.py` | Writes the values per position from the logits | `e601015fe9e9507638d9ce549334d53ca06002386832adf7bc93ac453280997b` |
| `evaluate.py` | Pools the texts, applies the limits, compares kernel and stock position by position, writes the verdict | `0e98c1fd6a37ef7a0bd208c944b1c92c049ae22add989ba5bfadbd264a81d78d` |
| `texts/c1` to `c5` | Five code texts: Rust, Python, Go, SQL, TypeScript. 2,040 tokens of each are used | in `prereg.json` |

The four files are as they were when registered, byte for byte, so their hashes can be checked. That is why they keep three things we would otherwise change: the working name `k-prereg`, default paths for two lock files of our test machine (`--gpu-lock`, `--build-lock`), and a call that unloads the model from a Lemonade server on the same machine (`--no-lemonade` turns it off).

## The rule

- **Builds:** stock HIP b13489, and the first candidate of the kernel (rc1) with `GGML_HIP_GLIMMER_Q4K=1`. Reference: stock Vulkan in FP32, 8 rows.
- **Primary question, 3 rows:** over all five texts together, changed greedy tokens, mean KL and the 99th percentile of KL of the kernel must each be at most 1.25 times stock's worst value over 3, 8, 9 and 16 rows.
- **Secondary:** the same limits for the kernel at 4, 8, 9 and 16 rows.
- **Reported whatever it shows:** kernel against stock at the same row count, position by position, with an exact McNemar test and bootstrap intervals.
- **No second attempt** with other texts or limits.

## How it was run

On 2026-12-25, registered at 21:25 UTC, first run started at 21:36 UTC. Gorgon Halo, Radeon 8065S, 192 GB, one boot, 25 parts in the registered order, no stall. `evaluate.py` gave the verdict from the files as registered.

**One deviation:** the test machine's Python had no `numpy`, which `extract_perpos.py` needs. The values per position were written there by a C++ program with the same formulas, which is not in this repository. `evaluate.py` checked every one of its 45 tables against the output of the check program for the same run.

## Limits

- Rows 5, 6 and 7 are not covered.
- Five texts cannot tell a ratio of 1.25 from chance. `prereg.json` estimates two things for it: the chance of failing the primary limit, 19.3 to 24.5%, and the chance that the interval of the paired difference excludes zero, 23.0 to 33.8%. At a ratio of 1.5 they are 63.5 to 77.8% and 62.2 to 81.5%.
- Code only. The texts were written for this test by an AI model, as the others in this folder were.
- The limits of the registration differ from those of [`../hip/tolerances-hip.json`](../hip/tolerances-hip.json): they pool five texts and compare with stock on the same texts.
