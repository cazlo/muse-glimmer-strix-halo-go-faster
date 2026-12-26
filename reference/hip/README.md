# Correctness harness for HIP

The test programs of [`../src`](../src) with [`harness-hip.patch`](harness-hip.patch), which `build.sh` applies to a copy. The sources in `../src` stay as they are.

The quantizer code in the patch was written for this project. It follows `ggml-org/llama.cpp` commit `b4db4ebf88c515e9d525c4065748741e0912e829`, `ggml/src/ggml-cuda/quantize.cu` and `vecdotq.cuh` ([MIT License](../../LICENSES/llama.cpp.txt)).

**What the patch changes:**

- The device and library are ROCm and `libggml-hip.so` when built with `CHECK_HIP`. The CPU fallback is still refused.
- The report also records variables that start with `GGML_CUDA_`, `GGML_HIP_`, `HIP_`, `HSA_`, `AMD_`, `ROC_`, `GPU_` or `DEBUG_`. Keep variables of your own with such names out of the environment: a wrapper variable of ours that started with `GPU_` made `check.sh` report a wrong setting.
- The scalar activation quantizer follows ggml-hip, which has two: one for the matrix-vector kernel (1 and 2 columns, or up to 8 for short or misaligned rows) and one for the kernels with more columns. The first case also recomputes the sum from the rounded scale. Each product is compared with the quantizer of the kernel it takes.
- With the [uniform kernel](../../patches/hip/README.md#the-uniform-kernel-0002-to-0005) a product may run in that kernel, which rounds the activations as the kernels for more columns do, at any number of columns. The program reads the kernel's counter in `libggml-hip.so` before and after each product, and takes the reference of the path that really ran.
- Weights and activations are in two buffers now, and the weight buffer is marked as weights. Otherwise the uniform kernel would refuse every test tensor.

**`tolerances-hip.json`** holds the limits for any HIP kernel. `calibrate_hip.py` made it from stock b13489 alone on 2026-12-25, before any tuning, with the rules used for Vulkan: 3 times stock's worst error plus a floor for single products, exactly 0 for the power-of-two cases, and 1.25 times stock's worst value over ten row counts for the whole model. sha256 `1b7025b918ce5a3c76cc6d8972a6e7cb99ea752031211d2389aad18805f8e1e9`. The limits are tied to our build, reference and machine by hash.

`check.sh` in the parent folder runs HIP builds since 2026-12-25: `--backend hip`, or it sees `libggml-hip.so`. It then uses `tolerances-hip.json`, the row counts 1, 2, 3, 4, 7, 8, 9, 12, 16 and 17, and removes inherited `GGML_HIP_*` and `GGML_CUDA_*` variables. There is no log of the paths taken on HIP. Instead, `GGML_HIP_GLIMMER_Q4K=1` in the settings turns the kernel's counters on, and with that setting or `--expect glimmer_q4k` the evaluation requires counters in the logs and at least one product in the kernel for every requested stage. **That is weak evidence:** one product is enough, and the counters do not say which results ran in the kernel. The flag `glimmer_dispatched` of each result in the single-product output does: in [our run](../../results/2026-12-25-hip-uniform-q4k/README.md#single-products) 70 of 1,717. With stock HIP, `AMD_LOG_LEVEL=3` prints the name of every kernel.

```bash
reference/check.sh out/hip "GGML_HIP_GLIMMER_Q4K=1 GGML_HIP_FEW_WIDE=1" --expect glimmer_q4k --only single \
  --tools-dir out/harness-hip --model "$T" --draft "$D" --out-dir out/check-hip
```

**Tested this way:** the stages for single products and whole-model logits, on the first candidate of the uniform kernel, with the files in this folder ([results](../../results/2026-12-25-hip-uniform-q4k/README.md#correctness)). The command above is a shortened form of ours and was not run as written. **A limit:** when the whole model runs in several parts, `check.sh` merges them and keeps the provenance of the first part without comparing it with the others. In our runs the parts had the same header, checked afterwards by hand. **Not tested:** the server stage on HIP, and the Vulkan path of the changed `check.sh`, `evaluate.py` and `server_check.py`, which was not run again after the change.

`T` and `D` are the paths of target and drafter, as in the [parent folder](../README.md#running-it). The last command writes limits for your machine; ours are in `tolerances-hip.json`.

```bash
reference/hip/build.sh work/src out/hip out/harness-hip localhost/llama-hip-build:$(sha256sum packaging/hip/Containerfile | cut -c1-12)
export LD_LIBRARY_PATH=$PWD/out/hip
out/harness-hip/vk_mulmat_check --backend-dir out/hip --model-gguf "$T" --drafter-gguf "$D" --out single_hip.json
out/harness-hip/vk_logits_check --backend-dir out/hip --model "$T" --ref ref_logits.bin --ubs 1,2,3,4,7,8,9,12,16,17 --out whole_hip.json
python3 reference/hip/calibrate_hip.py single_hip.json tolerances.json whole_hip.json
```

`ref_logits.bin` is the FP32 reference that [`../baseline.sh`](../baseline.sh) writes with stock Vulkan. The row counts were run in four groups here, not in one call. Run the programs under [`bench/watch.py`](../../bench/watch.py).
