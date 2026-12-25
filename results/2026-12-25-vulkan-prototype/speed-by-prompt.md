# Speed by prompt

tok/s, with tokens per step in brackets. Made with `bench/text_table.py`.

## Nine old prompts, two passes

| Prompt | stock, 6 drafts | stock, 7 drafts | Q4K_WIDE16=1, 9 drafts | Q4K_WIDE16=1, 11 drafts | Q4K_WIDE16=1, 15 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-edit | 50.3 (4.74 per step) | 44.7 (4.64 per step) | **62.8** (6.16 per step) | 54.7 (5.47 per step) | 53.8 (5.76 per step) |
| code-js | 54.3 (5.17 per step) | 53.2 (5.57 per step) | 58.4 (5.79 per step) | 58.5 (5.94 per step) | **72.2** (7.79 per step) |
| code-py | 58.1 (5.64 per step) | 54.6 (5.83 per step) | 67.9 (6.98 per step) | 72.8 (7.70 per step) | **77.0** (8.63 per step) |
| agent-json | 63.6 (6.15 per step) | 63.3 (6.77 per step) | 79.3 (8.22 per step) | 90.2 (9.59 per step) | **97.5** (11.00 per step) |
| reason-debug | 28.5 (2.75 per step) | 27.5 (2.94 per step) | **29.0** (2.95 per step) | 27.9 (2.95 per step) | - |
| reason-math | 46.4 (4.50 per step) | 45.2 (4.83 per step) | 48.3 (5.04 per step) | **51.6** (5.48 per step) | - |
| prose-explain | 39.3 (3.76 per step) | 48.1 (5.10 per step) | **55.5** (5.61 per step) | 42.5 (4.36 per step) | - |
| prose-letter | 48.3 (4.62 per step) | 44.4 (4.69 per step) | 54.0 (5.38 per step) | **55.9** (5.80 per step) | - |
| prose-story | 26.7 (2.54 per step) | **33.3** (3.52 per step) | 23.4 (2.29 per step) | 26.4 (2.72 per step) | - |
| ms per step, median over prompts | 95.6 | 105.9 | 100.7 | 103.7 | 110.2 |
| all tokens / all time | 41.4 tok/s | 41.2 tok/s | 44.6 tok/s | 44.6 tok/s | 76.6 tok/s |
| harmonic mean over prompts | 42.6 tok/s | 43.5 tok/s | 46.2 tok/s | 46.2 tok/s | 71.8 tok/s |
| unfinished answers | 0 | 0 | 0 | 0 | 0 |

## Twelve new prompts, one pass

| Prompt | stock, 6 drafts | stock, 7 drafts | Q4K_WIDE16=1, 9 drafts | Q4K_WIDE16=1, 11 drafts | Q4K_WIDE16=1, 15 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| new-code-c-fix | 46.2 (4.41 per step) | 43.9 (4.62 per step) | 50.4 (5.11 per step) | 52.9 (5.46 per step) | **54.4** (5.96 per step) |
| new-code-go | 43.7 (4.14 per step) | 43.4 (4.54 per step) | 49.4 (4.89 per step) | 50.7 (5.12 per step) | **50.9** (5.45 per step) |
| new-code-py-tests | 43.9 (4.20 per step) | 43.0 (4.53 per step) | 43.6 (4.44 per step) | **48.9** (5.06 per step) | 40.4 (4.41 per step) |
| new-code-rust-fix | 50.8 (4.78 per step) | 47.8 (4.98 per step) | 59.0 (5.82 per step) | 62.4 (6.27 per step) | **65.1** (6.97 per step) |
| new-code-sql | 52.6 (4.98 per step) | 51.3 (5.35 per step) | 59.6 (5.89 per step) | **66.4** (6.76 per step) | 66.2 (7.10 per step) |
| new-code-ts-edit | 48.6 (4.54 per step) | 46.9 (4.82 per step) | 52.5 (5.15 per step) | **56.1** (5.62 per step) | 55.4 (5.85 per step) |
| new-json-tools | 56.8 (5.45 per step) | 52.0 (5.51 per step) | 61.6 (6.32 per step) | 63.8 (6.64 per step) | **72.6** (8.07 per step) |
| new-reason-capacity | **39.6** (3.84 per step) | 35.9 (3.85 per step) | 38.0 (3.97 per step) | 39.4 (4.18 per step) | - |
| new-reason-logic | 44.7 (4.32 per step) | 43.8 (4.69 per step) | 47.8 (4.97 per step) | **54.2** (5.77 per step) | - |
| new-prose-bread | 25.8 (2.44 per step) | **44.9** (4.77 per step) | 25.0 (2.52 per step) | 24.8 (2.53 per step) | - |
| new-prose-email | 34.9 (3.31 per step) | 33.6 (3.53 per step) | 49.2 (5.03 per step) | **51.6** (5.34 per step) | - |
| new-prose-harbour | 22.9 (2.16 per step) | 29.8 (3.14 per step) | 43.3 (4.44 per step) | **46.4** (4.87 per step) | - |
| ms per step, median over prompts | 94.8 | 105.1 | 101.4 | 103.1 | 107.1 |
| all tokens / all time | 41.2 tok/s | 40.5 tok/s | 44.7 tok/s | 47.2 tok/s | 56.3 tok/s |
| harmonic mean over prompts | 39.6 tok/s | 41.9 tok/s | 45.7 tok/s | 48.3 tok/s | 56.0 tok/s |
| unfinished answers | 0 | 0 | 0 | 0 | 0 |

## Choosing pass, nine old prompts

| Prompt | Q4K_WIDE16=1, 8 drafts | Q4K_WIDE16=1, 9 drafts | Q4K_WIDE16=1, 11 drafts | Q4K_WIDE16=1, 15 drafts |
| --- | ---: | ---: | ---: | ---: |
| code-edit | 48.2 (4.76 per step) | **61.9** (6.16 per step) | 54.5 (5.47 per step) | 54.3 (5.76 per step) |
| code-js | 53.5 (5.31 per step) | 58.8 (5.79 per step) | 58.8 (5.94 per step) | **71.6** (7.79 per step) |
| code-py | 56.1 (5.64 per step) | 67.8 (6.98 per step) | 73.2 (7.70 per step) | **77.1** (8.63 per step) |
| agent-json | 73.8 (7.52 per step) | 79.4 (8.22 per step) | 90.7 (9.59 per step) | **98.1** (11.00 per step) |
| reason-debug | 28.1 (2.85 per step) | **28.4** (2.95 per step) | 27.9 (2.95 per step) | 26.9 (3.01 per step) |
| reason-math | 50.4 (5.20 per step) | 48.4 (5.04 per step) | **51.7** (5.48 per step) | 49.7 (5.56 per step) |
| prose-explain | 29.7 (2.91 per step) | **55.9** (5.61 per step) | 42.4 (4.36 per step) | 26.7 (2.88 per step) |
| prose-letter | 52.6 (5.19 per step) | 53.7 (5.38 per step) | 55.9 (5.80 per step) | **60.6** (6.67 per step) |
| prose-story | **46.0** (4.57 per step) | 23.1 (2.29 per step) | 26.4 (2.72 per step) | 26.9 (2.94 per step) |
| ms per step, median over prompts | 99.4 | 100.2 | 103.8 | 109.9 |
| all tokens / all time | 43.8 tok/s | 44.3 tok/s | 44.6 tok/s | 41.8 tok/s |
| harmonic mean over prompts | 44.9 tok/s | 45.9 tok/s | 46.3 tok/s | 44.1 tok/s |
| unfinished answers | 0 | 0 | 0 | 0 |

## Small patches, nine old prompts, one pass

| Prompt | stock, 6 drafts | stock, 7 drafts | WIDE=12:2 SPLIT=17:8, 9 drafts | WIDE=12:2 SPLIT=17:8, 11 drafts | WIDE=12:2 SPLIT=17:8, 15 drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-edit | 50.4 (4.74 per step) | 44.9 (4.64 per step) | **52.4** (5.39 per step) | 48.7 (5.69 per step) | 40.1 (5.43 per step) |
| code-js | 54.4 (5.17 per step) | 53.2 (5.57 per step) | **62.7** (6.49 per step) | 58.1 (6.88 per step) | 57.9 (7.97 per step) |
| code-py | 58.3 (5.64 per step) | 54.5 (5.83 per step) | **65.7** (7.05 per step) | 60.3 (7.34 per step) | 56.4 (7.97 per step) |
| agent-json | 63.7 (6.15 per step) | 63.3 (6.77 per step) | 76.6 (8.21 per step) | 77.9 (9.57 per step) | **79.5** (11.30 per step) |
| reason-debug | **28.5** (2.75 per step) | 27.5 (2.94 per step) | 27.8 (2.98 per step) | 25.1 (3.07 per step) | 21.4 (3.03 per step) |
| reason-math | 46.5 (4.50 per step) | 45.1 (4.83 per step) | **51.3** (5.51 per step) | 40.7 (5.03 per step) | 37.2 (5.29 per step) |
| prose-explain | 39.4 (3.76 per step) | 48.0 (5.10 per step) | **54.4** (5.75 per step) | 47.2 (5.70 per step) | 30.8 (4.28 per step) |
| prose-letter | 48.5 (4.62 per step) | 44.3 (4.69 per step) | **51.0** (5.37 per step) | 48.3 (5.81 per step) | 43.5 (6.08 per step) |
| prose-story | 26.8 (2.54 per step) | **33.3** (3.52 per step) | 25.3 (2.64 per step) | 21.6 (2.57 per step) | 21.9 (3.05 per step) |
| ms per step, median over prompts | 95.3 | 106.2 | 105.5 | 120.8 | 139.7 |
| all tokens / all time | 41.4 tok/s | 41.1 tok/s | 44.7 tok/s | 39.7 tok/s | 35.7 tok/s |
| harmonic mean over prompts | 42.6 tok/s | 43.4 tok/s | 45.9 tok/s | 40.9 tok/s | 36.4 tok/s |
| unfinished answers | 0 | 0 | 0 | 0 | 0 |
