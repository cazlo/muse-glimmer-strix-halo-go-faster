# Building llama.cpp b13489 with HIP for gfx1151

`build.sh` builds llama-server, llama-bench, llama-perplexity and test-backend-ops in a pinned Ubuntu 22.04 container with ROCm 10.2.0 (rootless podman, no GPU needed). The result runs on the host without an installed ROCm: the needed ROCm files are copied to `rocm/` beside the binaries. This is a development build for measurements, not a release archive. **Do not redistribute the output folder:** it holds AMD's libraries without their notices, two of them under the LGPL. What a release needs is in the [architecture](../../docs/architecture.md#hip-build).

```bash
packaging/hip/build.sh --out out/hip --jobs 20 \
  --patch patches/vulkan/0004-tests-time-cycled-mul-mat.patch \
  --patch patches/vulkan/0005-tests-uniform-q4k-blocks.patch \
  --patch patches/tests/0001-tests-mul-mat-32-rows.patch
out/hip/llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash --spec-draft-n-max 15 \
  --ctx-size 16384 --parallel 1 --jinja --host 127.0.0.1 --port 18080
```

The three patches touch `tests/` only and add timing cases to `test-backend-ops`. `build-info.txt` says whether anything outside `tests/` was patched. The first build took under 5 minutes on Gorgon Halo with 20 jobs, 2 of them for the image.

**ROCm:** 16 packages, version 10.2.0-2, from AMD's signed apt repository, 475 MiB to download. The index is signed on 2026-11-12, the files are dated 2026-11-18. AMD publishes the BLAS, SPARSE and SOLVER kernels per GPU, and we install only those for gfx1151; the other packages are the same for every GPU. `rocm-packages.txt` in the output lists the SHA-256 of each package.

**Pinned:** base image by digest, Ubuntu packages by archive snapshot, ROCm by version and signing key, llama.cpp by commit. Base image, snapshot and GCC are those of the [Vulkan build](../vulkan/README.md).

**Differences from our Vulkan build:** `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_EXPORT_METRICS=ON` in place of `-DGGML_VULKAN=ON`, and a library path that also looks in `rocm/lib`. That path is a `RUNPATH`, so a ROCm folder in `LD_LIBRARY_PATH` is loaded first; a release must use `RPATH`. llama.cpp's defaults stay: HIP graphs on, no virtual memory management. The metrics option writes registers, scratch and occupancy of every kernel to `build.log`.

**Size:** `rocm/` is 547 MB, most of it for the BLAS libraries that ggml-hip links, and `libggml-hip.so` 129 MB.

**Host:** Linux 6.18.4 or newer (or the same fix for gfx1151), read and write access to `/dev/kfd` and `/dev/dri/renderD*`. We ran it outside a container, so SELinux settings did not matter.

**Before running it, read about the hang.** An open AMD report describes compute queues on this chip that stop under 4-bit matrix load, and killing the hung process can wedge the GPU ([references 44 and 45](../../docs/references.md#r44)). [`bench/watch.py`](../../bench/watch.py) runs a job, looks for progress and for messages in the kernel log, and freezes the runner instead of killing the server.
