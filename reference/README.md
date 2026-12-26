# Vulkan Prototype Correctness Harness

**Verdict, limits of the method and the follow-up on new prose:** [design, section 8](../docs/design/muse-glimmer-1.5-gfx1151.md#8-numerics-and-correctness). In short: one failure on the limits fixed beforehand (prose, 9 rows, 99th percentile of the KL divergence), and a pass on new prose under a rule registered before the run.

**The tested build** is called `proto-21774e30edc6` in the registered rule, after its source tree. It also held a patch for narrower INT8 tiles whose switch was never set. Its new shader is the same binary as in the [published series](../patches/vulkan/README.md).

**Registered rule:** [`prose-prereg/prereg.json`](prose-prereg/prereg.json). The program that pooled its five texts is not included; the figures per text are in [`correctness-prose.csv`](../results/2026-12-25-vulkan-prototype/correctness-prose.csv). The rule contradicts itself on the 99th percentile. It names the harness function `percentile_sorted`, which takes the value at position `ceil(0.99 * n) - 1`, but writes the formula as `floor(0.99 * (n - 1))`, one position lower for some lengths. The harness code is older than the rule and produced the verdict, so its count is the main figure: stock's worst is 0.00316, the limit 0.00395, and the prototype reaches 0.00303 to 0.00334. By the formula they are 0.00313, 0.00392 and 0.00303 to 0.00333. The prototype passes by both.

**HIP:** the same programs check HIP builds, with their own patch and limits: [`hip/`](hip/README.md). A second registered rule, on code texts for the uniform HIP kernel, is in [`code-prereg/`](code-prereg/README.md). A third, for the wide HIP kernel at 17 to 512 rows, is in [`wide-prereg/`](wide-prereg/README.md).

**Labels** such as "B1-B7" and "H6" in the tolerance files refer to review notes that are not published. The files stay unchanged because the verdict cites their hash.

Correctness suite and stock `b13489` tolerance calibration (`schema_version: 2`) for the Muse Glimmer 1.5 30B Vulkan prototype, based on section 8 of `docs/design/muse-glimmer-1.5-gfx1151.md`.

## Licence & Attribution

- Original harness code in this directory is MIT-licensed.
- `get_scale_min_k4` in `src/vk_mulmat_check.cpp` is adapted from `ggml-org/llama.cpp` commit `b4db4ebf88c515e9d525c4065748741e0912e829`, `ggml/src/ggml-quants.c:889-896` ([MIT License](../LICENSES/llama.cpp.txt)).
- The scalar `Q8_1` activation quantizer in `src/vk_mulmat_check.cpp` follows `ggml-org/llama.cpp` commit `b4db4ebf88c515e9d525c4065748741e0912e829`, `ggml/src/ggml-vulkan/vulkan-shaders/quantize_q8_1.comp:58-117` ([MIT License](../LICENSES/llama.cpp.txt)).
- The texts under `texts/` (`code.txt`, `reasoning.txt`, `prose.txt`), `prose-prereg/texts/` (`p1` to `p5`) and `code-prereg/texts/` (`c1` to `c5`): Written for this test by an AI model (Gemini 4 Neon); not taken from any source. The comment "Self-written" at the top of `texts/code.txt` means the same. The file is left as it is, because the limits are tied to its hash.
- The texts under `wide-prereg/texts/` (`w1` to `w5`): Written for that test by an AI model (Claude); not taken from any source.

## Prototype vs Release Scope

**Covered in prototype scope:**
- **Section 8, item 2 (path verification)**: `check.sh` runs all stages with `GGML_VK_LOG_MUL_MAT=1` and requires `--expect "<path>:<lo>-<hi>:<types>[:M=lo-hi][:K=lo-hi];..."` whenever any non-empty environment setting is supplied. `evaluate.py` requires non-empty `vk_mul_mat_total` logs from every requested stage, requires every expected row count in `[lo..hi]` (and every evaluated `ub` in `whole_model`) to execute on its expected path, fails on any `ignored:` warning, and fails on any unexpected path dispatch (including fused products falling back to stock).
- **Section 8, item 3 (single matrix product)**: `src/vk_mulmat_check.cpp` tests `q4_K x f32` and drafter `bf16 x f32` at 1 through 17 rows across 101 cases (1,717 row products): all 6 target `q4_K` shapes (`19968x6656`, `6656x19968`, `4096x6656`, `6656x4096`, `256x6656`, `202048x6656`), small/odd `q4_K` shapes (`33x256`, `33x768`, `64x512`, `128x768`, `129x1280`, `35x2304`), 3 real target FFN tensors, 3 drafter `bf16` shapes (`1664x6656`, `256x6656`, `33x256`), 2 real drafter `bf16` tensors, 13 `mixed_uniform` `q4_K` cases (including `M >= 2048` tails not divisible by 64: `2049x6656`, `2111x6656`, `4127x6656`, short-K `2048x512`, mixed uniform/non-uniform rows within each 64-row subgroup, period-4 `[a,b,c,d,a,b,c,d]` codes, and single differing codes in all 16 scale/min positions), 2 `exact_pow2` zero-tolerance cases (`2111x6656`, `256x6656`), and 2 shared-activation reuse graphs (`shared_act_256x6656` and cross-path `shared_act_cross_4096_256x6656`).
  - Output buffers are allocated inside 8 KiB NaN-pattern (`0x7FC0BEEF`) guards on both sides before each dispatch; every output element must be finite and overwritten, every guard byte unchanged, and W/B input buffers unchanged on readback.
  - Within-run column comparisons report both `vs_narrow_n9_17` (columns of `N = 9..17` vs narrow `N <= 8`; `--expect-narrow-exact` requires 0 ULP) and `vs_w17_n9_16` (columns of `N = 9..16` vs `N = 17` of the same shader; `--expect-width-exact` requires 0 ULP).
  - Exact power-of-two cases (`exact_pow2`) enforce **0.0 error (no tolerance)** against both FP64 and quantized references in any float summation order, replacing narrow-shader 0 ULP checks when a shader uses a different float order.
  - BF16 path-aware bucket: when `--expect` routes `bf16` at `N >= 9` through `vec` or `vec_split` (which keep full FP32 activations), `evaluate.py` evaluates against the frozen stock `vec_f32` bucket (stricter on FP64 error than stock's BF16-truncated `mat_bf16` bucket).
  - Note on `offset_view`: tests 4-byte and 12-byte activation offsets (non-`vec4`), 1-row weight offsets, and 12-byte output offsets for both `q4_K` and `bf16`. On Mesa RADV where `minStorageBufferOffsetAlignment == 4`, true buffer misalignment cannot occur for FP32 tensors, so this exercises descriptor/offset handling rather than the misaligned-buffer fallback.
  - Note on `Q8_1` codes: activation codes (`u_j`, `a_j`, `t_j`) are verified indirectly through the `q4_K x Q8_1` product against the scalar `quantize_q8_1.comp` reference rather than dumping the internal Vulkan staging buffer.
  - Synthetic non-tie cases keep `x * d_inv` away from `.5` rounding ties so 1-ULP GPU reciprocal differences do not flip codes; `odd_129x1280:tie_boundary` tests boundary behavior separately.
  - **Absolute vs relative errors on `extreme`**: synthetic `extreme` inputs have very large dot-product magnitudes (`ref_rms` up to `5.23e5` for `q4_K 6656x19968` and `2.18e3` for `bf16 1664x6656`). A stock absolute error of `0.697` on `q4_K extreme` is `1.34e-6` relative (`~10` FP32 ULPs at `5e5`), and `8.86` on `bf16 extreme` is `4.06e-3` relative (from BF16 activation truncation at `N >= 9`). Both absolute and relative (`err / ref_rms`) errors are recorded in JSON and tolerances.
- **Section 8, item 4 (reduced whole-model check)**: `src/vk_logits_check.cpp` pins the Vulkan device via `llama_model_params.devices` (refusing CPU fallback) and evaluates 2,040 tokens (`code` `[0, 680)`, `reasoning` `[680, 1360)`, `prose` `[1360, 2040)`) in strict micro-batches of `1, 4, 7, 8, 9, 12, 16, 17` rows with `output_logits=true` on every token (the trailing `n_tokens % ub` tokens — 3, 6, and 8 tokens at `ub = 7, 9, 16` — are omitted so 100% of dispatches have exact `N == ub` rows). Compares against both:
  1. Pure-FP32 stock Vulkan reference (`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_F16=1`, verified to run `mul_mat_vec_q4_k_f32_f32` with zero activation rounding).
  2. Stock `b13489` logits at the **same row count `ub`** (same `Q8_1` codes; only float order differs). This comparison is reported, not judged, unless `--require-bitwise` is given; the reason is in the policy note below.
- **Section 8, item 5 (reduced server check)**: `scripts/server_check.py` refuses busy ports, launches `llama-server` on `127.0.0.1` with a random per-run `--alias` and `--api-key`, pins the chat-template date via `--prompt-date` (passed as `current_date` in `--chat-template-kwargs` and every request's `chat_template_kwargs`, plus `TZ=UTC`) and verifies via `POST /apply-template` that every launched server (baseline and candidate) renders the exact same `Current date: YYYY-MM-DD.`, verifies `/v1/models` identity and process liveness on every request, and checks: drafts 6 and 15 (switch off vs on, `finish_reason == "stop"`, known prompt answers, draft acceptance floors, first divergence position), two concurrent slots vs solo, cancelled streaming request + recovery, prompt-cache reuse, one OpenAI function tool call (`finish_reason == "tool_calls"`), and one 64x64 solid-red PNG image followed by a text turn (`--mmproj`).

**Deferred to release work:**
- **Section 8, item 1**: private packed-weight unpacking and fallback tests (not needed until a private weight layout exists).
- **Section 8, item 4 (full)**: Hugging Face Transformers FP32 CPU reference and 32K context evaluation.
- **Section 8, item 5 (full)**: >2 concurrent slots stress, forced rejected-first-draft injection, and HIP asynchronous / graph-capture on/off matrix.

## Tolerances (`tolerances.json`, `tolerances-v2.json`, and `tolerances-v1.json`)

The initial `tolerances-v1.json` was archived because its whole-model limits were too loose to catch realistic faults: all-vocabulary `max_logit_err` (`14.9`) yielded a greedy flip margin gate (`29.7`) wider than the model's `+-20` softcapped logits, and `worst_kl` (`3.89`) was dominated by a single sensitive prose token (`pos 1617`).

`tolerances-v2.json` was frozen strictly from stock `b13489` (`b4db4ebf88c515e9d525c4065748741e0912e829`) on `Gorgon Halo, Radeon 8065S, 192 GB` (Mesa 26.3.2 RADV) before any patched binary was evaluated. Its active whole-model gates (`vs_ref`) and all 85 original single-product limits remain **byte-identical** in `tolerances.json`, which adds 16 stock-calibrated single-product cases (`mixed_uniform`, `exact_pow2`, `shared_act_cross`) and stock's 16-pair `mat->vec` reference summary:
- **Active pass/fail gates**:
  1. **Single product**: per-(case, kind, path) limits (`3.0 * worst_stock + floor`), **0.0 exact** on `exact_pow2`, zero integrity faults, optional `--expect-narrow-exact` / `--expect-width-exact`.
  2. **Whole model `vs_ref` (v2 limits unchanged)**: greedy flips `<= 40` (`1.25x` stock `32`), max flipped reference margin `<= 1.1515` (`1.25x` stock `0.9212`), per-section (`code`, `reasoning`, `prose`) and overall `mean`/`p99`/`worst` KL and top-20 `p99`/`max` logit error (`1.25x` stock).
  3. **Server check**: pinned `--prompt-date` (`current_date` + `TZ=UTC`, verified via `/apply-template`), identity check, known answers, acceptance floors, multi-slot, cancel, cache, tool call, vision + text.
  4. **Pipeline log**: per-stage non-empty logs, every expected row count present, shape-aware `M`/`K` rules, zero `ignored:` warnings, zero unexpected paths (including fused).
  5. **Bitwise vs stock (switch off)**: `--require-bitwise` gates exact hash equality on all 1,717 single products and `memcmp` equality on all 8 whole-model `ub`s.
- **Same-row-count `vs_stock` policy change (plain disclosure)**: In `tolerances-v2.json`, `vs_stock` was gated against stock's single `ub=8` vs `ub=16` pair. After a patched build (`GGML_VK_MMV_WIDE=12:2 GGML_VK_MMV_SPLIT=17:8`, which achieved 0 ULP vs narrow stock on every single product and passed `vs_ref`) failed that v2 gate at `ub = 9, 12, 16, 17` — and stock-only pairwise checks showed that `stock(8 vs 16)` mixes different row counts/attention paths and is narrower than stock's own `ub=7` vs `ub=8` spread — the v2 FAIL was kept on record and `vs_stock` for patched runs was changed to a **reported figure only** (printed alongside stock's 16 `mat->vec` pairs and the v2 diagnostic), rather than widening a gate post-hoc. Only stock data set every number in `tolerances.json`.
- **Provenance & completeness**: `tolerances.json` binds stock library SHA-256 hashes, `ref_logits.bin` SHA-256, every per-`ub` stock dump SHA-256, `single_stock_ext.json` SHA-256, text hashes, model fingerprint, device name, and the full expected 101-case/row/`ub` manifest. `evaluate.py` prints the tested `libggml-vulkan.so` and `libllama.so` SHA-256 in every verdict, requires all stages to share one library hash, rejects active faults and `vk_env` mismatches, and emits `PARTIAL` (never `PASS`) on omitted stages/ubs.

## Running it

From the root of this repository, on a machine with podman and a `gfx1151` GPU. Build stock, the prototype and the test programs:

```bash
packaging/vulkan/build.sh --out out/stock --jobs 24
packaging/vulkan/build.sh --out out/prototype --patches patches/vulkan --jobs 24
reference/build.sh --llama-src work/src --lib-dir out/stock --out out/harness \
  --image "localhost/llama-vulkan-build:$(sha256sum packaging/vulkan/Containerfile | cut -c1-12)"
```

**The limits in `tolerances.json` fit our machine only.** They are tied to the hashes of our stock build, our reference and our device. Measure your own stock build first:

```bash
G=/path/to/Muse-Glimmer-1.5-30B-GGUF
T=$G/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
D=$G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
P=$G/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
reference/baseline.sh out/stock out/harness "$T" "$D" out/baseline \
  --machine "your machine" --driver "your Mesa version"
```

Then check the prototype against it. `--expect` names the shader that every product with 9 to 17 rows must take:

```bash
reference/check.sh out/prototype "GGML_VK_Q4K_WIDE16=1" --expect-width-exact \
  --expect 'q4k_wide:9-17:q4_K:M=2048-999999:K=1-24576;vec_split:9-17:q4_K:M=1-2047;vec_split:9-17:bf16' \
  --tools-dir out/harness --model "$T" --draft "$D" --mmproj "$P" \
  --ref-logits out/baseline/ref_logits.bin --stock-ub-dir out/baseline/stock-ubs \
  --stock-single out/baseline/single_stock.json --tolerances out/baseline/tolerances.json \
  --out-dir out/check
```

**Expect `FAIL` with exactly one entry:** prose at 9 rows, `p99_kl=0.2503 exceeds 0.1772`. That is the recorded failure of the prototype.

Run this way on our machine on 2026-12-25, from the files in this folder and the published series. `baseline.sh` took 9 minutes and gave the same limits as `tolerances.json`. `check.sh` took 10 minutes; its paths were judged again afterwards, because the first `--expect` also named weight rows above 24,576, which the single products do not contain. Not tried on another machine.

`check.sh` removes all inherited `GGML_VK_*` variables, wants an empty `--out-dir` and prints a JSON verdict with file names and hashes only. It exits with 0 on `PASS` or `PARTIAL` and with 1 on `FAIL`. `--fault corrupt|scale10|drop_row_dmin|unwritten_col|oob_write` injects an error to show that it is found.
