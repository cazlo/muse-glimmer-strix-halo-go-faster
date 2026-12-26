# Registered check of the wide HIP kernel, 17 to 512 rows

Texts, row counts, formulas and limits were fixed before the [wide kernel](../../patches/hip/README.md#the-wide-kernel-0006-to-0008) ran for the first time. Result: [pass](../../results/2026-12-25-hip-prompt-reading/README.md#whole-model), with a mean KL above stock's.

| File | Content | sha256 |
| --- | --- | --- |
| `prereg.json` | The registration: texts with their hashes, row counts, formulas, limits | `977d420d239e6a14e49da95de0f2db0c0d1b0681a17dd99ebee45a10acdfd3dd` |
| `evaluate.py` | Checks the runs, applies the limits, writes the verdict. `--self-test` runs it on made-up results | `e252e4908d47f8367c4253ef05077b911649320e93e91fc8f2c19f026d5f28ac` |
| `perpos.cpp` | KL, changed token and margin per position from two logit files | `7878ae2d1d836ef8708ec52eb762e54007c138e3b3cd5d5f99448d36b6e93ea0` |
| `texts/w1` to `w5` | C++, Kotlin, a short story, worked problems, an operations document. 2,048 tokens of each are used | in `prereg.json` |

- **Rule:** at 32, 64, 256, 504 and 512 rows, changed greedy tokens, mean KL and the 99th percentile of KL of the kernel, over all five texts, must each be at most 1.25 times stock's worst value over these row counts. Reference: stock Vulkan in FP32, 8 rows.
- **Stock ran first,** and its results and limits were frozen before the kernel's.
- **24 rows** ran later on the same texts, without a limit set beforehand.
- Five texts can hardly tell a factor of 1.25 from chance; the registration says so.
- The texts were written for this test by an AI model (Claude). The word `rc2` in the files is the working name of the [kernel for 3 to 16 rows](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005).
