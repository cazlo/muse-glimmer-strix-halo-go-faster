# Speed per prompt

Made with `bench/pair_ci.py`. tok/s, in brackets tokens per step. `stock` is stock Vulkan, `wide16` the Vulkan prototype, `hip` stock HIP; the number is the draft limit. One pass, all in one session.

## Code

| Prompt | hip, 11 | hip, 14 | hip, 15 | stock, 6 | wide16, 11 | wide16, 15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code-py | 62.8 (7.49) | 67.6 (8.20) | 70.7 (8.61) | 58.2 (5.64) | 73.0 (7.70) | 76.9 (8.63) |
| code-js | 60.0 (6.99) | 66.6 (7.85) | 67.4 (7.97) | 54.1 (5.17) | 58.3 (5.94) | 71.9 (7.79) |
| code-edit | 44.3 (5.08) | 49.5 (5.75) | 48.6 (5.69) | 50.1 (4.74) | 54.8 (5.47) | 54.2 (5.76) |
| new-code-go | 44.1 (5.07) | 44.2 (5.16) | 49.3 (5.76) | 43.7 (4.14) | 49.8 (5.12) | 50.7 (5.45) |
| new-code-rust-fix | 49.9 (5.73) | 52.2 (6.04) | 51.6 (6.04) | 50.7 (4.78) | 62.1 (6.27) | 65.2 (6.97) |
| new-code-sql | 59.1 (6.78) | 59.9 (7.01) | 62.2 (7.33) | 52.5 (4.98) | 66.4 (6.76) | 66.1 (7.10) |
| new-code-ts-edit | 51.3 (5.86) | 52.2 (6.02) | 52.6 (6.11) | 48.4 (4.54) | 56.7 (5.62) | 55.5 (5.85) |
| new-code-py-tests | 42.1 (4.84) | 36.6 (4.26) | 42.6 (4.98) | 44.8 (4.25) | 49.7 (5.04) | 40.9 (4.41) |
| new-code-c-fix | 46.6 (5.35) | 50.0 (5.80) | 48.4 (5.62) | 48.4 (4.59) | 53.8 (5.43) | 54.9 (5.92) |
| median over prompts | 49.9 | 52.2 | 51.6 | 50.1 | 56.7 | 55.5 |
| all tokens / all time | 53.4 | 55.3 | 57.9 | 51.3 | 60.0 | 60.7 |
| tokens per step | 6.21 | 6.51 | 6.85 | 4.89 | 6.13 | 6.58 |
| ms per step | 116.2 | 117.7 | 118.2 | 95.2 | 102.2 | 108.3 |
| unfinished answers | 0 | 0 | 0 | 0 | 0 | 0 |

| Comparison | Prompts | Gain in tok/s, median | 95% interval | Smallest to largest | Prompts slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| hip at 15 against stock at 6 | 9 | +8.7% | -3.0 to +21.6% | -5.0 to +24.6% | 2 |
| hip at 14 against stock at 6 | 9 | +3.3% | -1.2 to +16.3% | -18.2 to +23.1% | 2 |
| hip at 11 against stock at 6 | 9 | +0.9% | -6.1 to +10.8% | -11.7 to +12.5% | 4 |
| wide16 at 11 against stock at 6 | 9 | +14.0% | +9.4 to +25.4% | +7.7 to +26.3% | 0 |
| wide16 at 15 against stock at 6 | 9 | +16.1% | +8.1 to +32.2% | -8.7 to +33.0% | 1 |
| hip at 15 against wide16 at 15 | 9 | -6.3% | -11.8 to -2.9% | -20.8 to +4.1% | 8 |
| hip at 15 against wide16 at 11 | 9 | -7.2% | -14.3 to -1.1% | -16.9 to +15.7% | 8 |
| hip at 11 against wide16 at 11 | 9 | -13.4% | -19.3 to -9.5% | -19.7 to +2.9% | 8 |

## The other twelve prompts

| Prompt | hip, 11 | hip, 15 | stock, 6 | wide16, 11 |
| --- | ---: | ---: | ---: | ---: |
| agent-json | 80.7 (9.46) | 90.1 (10.93) | 63.1 (6.07) | 91.2 (9.48) |
| prose-explain | 52.2 (6.12) | 35.0 (4.11) | 31.5 (2.96) | 40.8 (4.15) |
| prose-story | 22.8 (2.64) | 34.1 (4.02) | 27.9 (2.64) | 23.5 (2.33) |
| reason-math | 48.5 (5.75) | 50.0 (6.06) | 46.7 (4.51) | 53.7 (5.65) |
| reason-debug | 25.0 (2.97) | 24.9 (2.99) | 29.0 (2.80) | 28.5 (3.00) |
| prose-letter | 49.6 (5.78) | 56.7 (6.70) | 48.3 (4.60) | 56.8 (5.79) |
| new-json-tools | 59.0 (6.86) | 67.4 (8.01) | 54.3 (5.18) | 64.0 (6.62) |
| new-reason-logic | 43.6 (5.16) | 47.8 (5.76) | 49.6 (4.79) | 53.6 (5.64) |
| new-reason-capacity | 33.6 (3.99) | 36.6 (4.41) | 38.6 (3.73) | 40.2 (4.25) |
| new-prose-email | 48.9 (5.80) | 49.4 (5.85) | 35.9 (3.38) | 35.6 (3.55) |
| new-prose-bread | 22.9 (2.63) | 23.2 (2.68) | 26.7 (2.51) | 25.4 (2.53) |
| new-prose-harbour | 41.3 (4.86) | 44.9 (5.39) | 34.0 (3.23) | 44.2 (4.52) |
| median over prompts | 46.0 | 46.4 | 37.2 | 42.5 |
| all tokens / all time | 37.5 | 39.6 | 38.8 | 40.9 |
| tokens per step | 4.42 | 4.74 | 3.72 | 4.25 |
| ms per step | 118.0 | 119.6 | 95.9 | 103.7 |
| unfinished answers | 0 | 0 | 0 | 0 |

| Comparison | Prompts | Gain in tok/s, median | 95% interval | Smallest to largest | Prompts slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| hip at 15 against stock at 6 | 12 | +14.2% | -4.4 to +27.9% | -14.2 to +42.8% | 4 |
| hip at 11 against stock at 6 | 12 | +3.2% | -13.4 to +24.6% | -18.2 to +65.4% | 5 |
| wide16 at 11 against stock at 6 | 12 | +11.5% | -1.3 to +23.6% | -15.8 to +44.6% | 4 |
| hip at 15 against wide16 at 11 | 12 | -4.1% | -9.9 to +3.4% | -14.2 to +45.3% | 8 |
| hip at 11 against wide16 at 11 | 12 | -9.9% | -12.5 to -4.8% | -18.7 to +37.4% | 10 |
