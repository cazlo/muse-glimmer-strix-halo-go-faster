# Gains by kind of text

Made with `bench/gain_ci.py` from `prompts-old.jsonl` and `prompts-new.jsonl`. Nine old prompts, two passes; twelve new prompts, one pass. Gains are in tok/s. "Too few" means fewer than three prompts.

### Prompts: nine old

| Text | Patched, drafts | Prompts | Tokens per step | ms per step | Gain on stock 6, median | 95% interval | Gain on stock 7, median | 95% interval | Gain on the better of both, median | 95% interval | Prompts slower than the better |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 9 | 3 | 6.57 | 101.2 | +17% | +8 to +25 | +24% | +10 to +41 | +17% | +8 to +25 | 0 |
| code | 11 | 3 | 6.83 | 103.6 | +9% | +8 to +25 | +22% | +10 to +33 | +9% | +8 to +25 | 0 |
| code | 15 | 3 | 7.82 | 110.0 | +32% | +7 to +33 | +36% | +20 to +41 | +32% | +7 to +33 | 0 |
| JSON | 9 | 1 | 8.22 | 103.7 | +25% | too few | +25% | too few | +25% | too few | 0 |
| JSON | 11 | 1 | 9.59 | 106.3 | +42% | too few | +42% | too few | +42% | too few | 0 |
| JSON | 15 | 1 | 11.00 | 112.8 | +53% | too few | +54% | too few | +53% | too few | 0 |
| reasoning | 9 | 2 | 3.58 | 102.4 | +3% | too few | +6% | too few | +3% | too few | 0 |
| reasoning | 11 | 2 | 3.71 | 105.7 | +5% | too few | +8% | too few | +5% | too few | 1 |
| prose | 9 | 3 | 4.29 | 99.4 | +12% | -13 to +41 | +15% | -30 to +22 | +12% | -30 to +15 | 1 |
| prose | 11 | 3 | 3.99 | 103.1 | +8% | -1 to +16 | -12% | -21 to +26 | -12% | -21 to +16 | 2 |
| all | 9 | 9 | 4.53 | 101.6 | +12% | +2 to +25 | +15% | +6 to +25 | +12% | +2 to +25 | 1 |
| all | 11 | 9 | 4.67 | 104.7 | +9% | -1 to +25 | +14% | -12 to +33 | +9% | -12 to +25 | 3 |

40 of 40 cases gave the same reply in every pass; their speed differs by 0.2% in the median, 1.3% at most.

Unfinished answers: 0 of 80. Prompt dates: 2026-12-25.

### Prompts: twelve new

| Text | Patched, drafts | Prompts | Tokens per step | ms per step | Gain on stock 6, median | 95% interval | Gain on stock 7, median | 95% interval | Gain on the better of both, median | 95% interval | Prompts slower than the better |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 9 | 6 | 5.15 | 99.8 | +11% | +4 to +15 | +14% | +7 to +20 | +11% | +4 to +15 | 1 |
| code | 11 | 6 | 5.62 | 101.9 | +16% | +13 to +24 | +20% | +15 to +30 | +16% | +13 to +24 | 0 |
| code | 15 | 6 | 5.73 | 107.9 | +17% | +3 to +27 | +21% | +6 to +33 | +17% | +3 to +27 | 1 |
| JSON | 9 | 1 | 6.32 | 102.7 | +8% | too few | +18% | too few | +8% | too few | 0 |
| JSON | 11 | 1 | 6.64 | 104.2 | +12% | too few | +23% | too few | +12% | too few | 0 |
| JSON | 15 | 1 | 8.07 | 111.1 | +28% | too few | +40% | too few | +28% | too few | 0 |
| reasoning | 9 | 2 | 4.33 | 104.4 | +1% | too few | +7% | too few | +1% | too few | 1 |
| reasoning | 11 | 2 | 4.66 | 106.1 | +10% | too few | +17% | too few | +10% | too few | 1 |
| prose | 9 | 3 | 4.12 | 102.0 | +41% | -3 to +89 | +45% | -44 to +47 | +41% | -44 to +45 | 1 |
| prose | 11 | 3 | 4.30 | 103.6 | +48% | -4 to +103 | +54% | -45 to +56 | +48% | -45 to +56 | 1 |
| all | 9 | 12 | 4.59 | 102.5 | +9% | +3 to +15 | +14% | +7 to +21 | +9% | +3 to +15 | 3 |
| all | 11 | 12 | 4.92 | 104.3 | +16% | +12 to +24 | +22% | +15 to +30 | +16% | +12 to +24 | 2 |

Unfinished answers: 0 of 55. Prompt dates: 2026-12-25.

### Prompts: together

| Text | Patched, drafts | Prompts | Tokens per step | ms per step | Gain on stock 6, median | 95% interval | Gain on stock 7, median | 95% interval | Gain on the better of both, median | 95% interval | Prompts slower than the better |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 9 | 9 | 6.01 | 100.7 | +13% | +8 to +17 | +15% | +10 to +24 | +13% | +8 to +17 | 1 |
| code | 11 | 9 | 6.34 | 102.9 | +15% | +9 to +25 | +20% | +14 to +30 | +15% | +9 to +25 | 0 |
| code | 15 | 9 | 6.95 | 109.1 | +18% | +7 to +32 | +24% | +17 to +36 | +18% | +7 to +32 | 1 |
| JSON | 9 | 2 | 7.58 | 103.3 | +17% | too few | +22% | too few | +17% | too few | 0 |
| JSON | 11 | 2 | 8.52 | 105.5 | +27% | too few | +33% | too few | +27% | too few | 0 |
| JSON | 15 | 2 | 9.99 | 112.2 | +41% | too few | +47% | too few | +41% | too few | 0 |
| reasoning | 9 | 4 | 3.79 | 103.0 | +3% | -4 to +7 | +6% | +6 to +9 | +3% | -4 to +7 | 1 |
| reasoning | 11 | 4 | 3.99 | 105.9 | +5% | -2 to +21 | +12% | +1 to +24 | +5% | -2 to +21 | 2 |
| prose | 9 | 6 | 4.23 | 100.4 | +26% | -8 to +65 | +18% | -37 to +46 | +14% | -37 to +43 | 2 |
| prose | 11 | 6 | 4.11 | 103.3 | +12% | -2 to +76 | +7% | -33 to +55 | +2% | -33 to +52 | 3 |
| all | 9 | 21 | 4.55 | 101.9 | +9% | +7 to +16 | +15% | +9 to +22 | +9% | +7 to +15 | 4 |
| all | 11 | 21 | 4.75 | 104.6 | +14% | +9 to +21 | +20% | +14 to +26 | +14% | +9 to +21 | 5 |

40 of 40 cases gave the same reply in every pass; their speed differs by 0.2% in the median, 1.3% at most.

Unfinished answers: 0 of 135. Prompt dates: 2026-12-25.
