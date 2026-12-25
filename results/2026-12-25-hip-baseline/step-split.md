# Where a 16-row step spends its time on stock HIP

Made with `bench/step_split.py` from two rocprofv3 kernel traces (300 output tokens, 15 drafts), one with HIP graphs and one without. Medians over the steps in which every product of the target ran in the kernel for 3 to 16 columns. Steps after a full draft have 16 rows; the last ones can be shorter.

| Part, ms per step | graphs on (28 steps) | graphs off (28 steps) |
| --- | ---: | ---: |
| FFN gate and up | 44.2 | 44.1 |
| FFN down | 25.2 | 25.2 |
| Q and output gate | 10.8 | 10.9 |
| O | 5.2 | 5.2 |
| output head | 3.9 | 3.9 |
| norms, rotary, SwiGLU, cache writes | 3.6 | 3.5 |
| K and V | 1.9 | 1.9 |
| flash attention | 1.9 | 1.9 |
| rounding activations | 1.3 | 1.3 |
| between kernels, under 20 us each | 3.7 | 4.0 |
| waiting for the CPU, gaps over 20 us | 1.9 | 2.0 |
| drafter: other Q4_K products | 9.2 | 9.2 |
| drafter: output head | 3.9 | 3.9 |
| drafter: everything else | 1.4 | 1.5 |
| drafter: BF16 products | 1.1 | 1.1 |
| drafter: top-k | 0.3 | 0.3 |
| whole step | 119.0 | 119.6 |
| kernels per step | 1875 | 1875 |
