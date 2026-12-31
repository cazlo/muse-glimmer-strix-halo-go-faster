# Building XDNA2 (NPU2) Co-Prefill Kernels from Source

This directory contains everything required to compile the Phase 3 **XDNA2 (`NPU2`) W4A4 `G=256`** kernels and XRT host shim from source (no precompiled `.xclbin`, `_insts.bin`, or `.so` binaries are committed to this repository).

## Contents

| File | Role |
| --- | --- |
| [mm_iu4_g256_2048.cc](mm_iu4_g256_2048.cc) | 32-core AIE2P full-K W4A4 `G=256` kernel (`aie::unpack(int4)`, `aie::mmul<8,8,8,int8_t,int8_t,acc32>`, `int16` group accumulators, 16-group `bfloat16` scale tiles → FP32) |
| [gen_iu4_2048.py](gen_iu4_2048.py) | IRON `mlir-aie` MLIR generator for `gate_up_256_iu4` (`256×6656×19968`) and `down_256_iu4` (`256×19968×6656`) with 4×8 `NPU2` core placement |
| [glimmer_npu_xdna2.cpp](glimmer_npu_xdna2.cpp) | XRT C-ABI host shim (`libglimmer_npu_xdna2.so`) loaded via `dlopen` by `mmq_npu_xdna2.cu` |
| [build.sh](build.sh) | End-to-end build script producing `gate_up_256_iu4.{xclbin,_insts.bin}`, `down_256_iu4.{xclbin,_insts.bin}`, and `libglimmer_npu_xdna2.so` |

## Prerequisites

1. **Kernel & Driver**:
   - Linux with `amdxdna` driver loaded and `/dev/accel/accel0` accessible (user in group `render` or world `rw`).
   - Boot with **`iommu=pt`** (note: `amd_iommu=off` disables `amdxdna` with `Running without IOMMU not supported`).
   - Raise `RLIMIT_MEMLOCK` to at least 64 MiB (needed for `amdxdna`'s 64 MiB `MAP_LOCKED` device heap). On Fedora or hosts with an 8 MiB default `ulimit -l`, add `/etc/security/limits.d/99-npu-memlock.conf`:
     ```text
     <username> - memlock unlimited
     ```
2. **XRT Runtime & Headers (`libxrt2` + `libxrt-npu2` + `libxrt-dev`)**:
   - On Ubuntu 24.04 (e.g. with the `lemonade-team/stable` PPA):
     ```bash
     sudo apt-get install -y libxrt2 libxrt-npu2 libxrt-dev
     ```
   - Or without `sudo` (if `libxrt2` + `libxrt-npu2` are already installed on the host), extract headers locally:
     ```bash
     mkdir -p /tmp/xrt-dev && cd /tmp/xrt-dev
     apt-get download libxrt-dev && dpkg-deb -x libxrt-dev_*.deb /tmp/xrt-dev
     export XRT_INC=/tmp/xrt-dev/usr/include
     ```
3. **IRON `mlir-aie` + `llvm-aie` (Peano) Python venv**:
   ```bash
   python3 -m venv /tmp/npu-venv
   source /tmp/npu-venv/bin/activate
   pip install --upgrade pip
   pip install mlir-aie -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels
   pip install llvm-aie -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
   ```

## Build

```bash
chmod +x npu/build.sh
VENV=/tmp/npu-venv ./npu/build.sh ./npu-xclbins
```

If XRT headers/libs live in a non-standard directory, pass `XRT_INC` and `XRT_LIB`:

```bash
VENV=/tmp/npu-venv XRT_INC=/tmp/xrt-dev/usr/include \
  XRT_LIB=/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2 \
  ./npu/build.sh ./npu-xclbins
```

This produces five runtime artifacts inside `./npu-xclbins`:
- `gate_up_256_iu4.xclbin` & `gate_up_256_iu4_insts.bin` (`256 × 6656 × 19968`)
- `down_256_iu4.xclbin` & `down_256_iu4_insts.bin` (`256 × 19968 × 6656`)
- `libglimmer_npu_xdna2.so`

## Running with `llama-bench` / `llama-server`

Apply [patches/prefill-p1p2p3-delta.patch](../patches/prefill-p1p2p3-delta.patch) (or [patches/prefill-p3-npu-only.patch](../patches/prefill-p3-npu-only.patch) on top of P1+P2), build `llama.cpp`, and launch with `LLAMA_NPU_COPREFILL=1`:

```bash
LD_LIBRARY_PATH=./out/prefill-p3:./out/prefill-p3/rocm/lib:./npu-xclbins:/usr/lib/x86_64-linux-gnu \
LLAMA_NPU_XCLBIN_DIR=./npu-xclbins \
LLAMA_IU4_PREFILL=1 LLAMA_NPU_COPREFILL=1 \
./out/prefill-p3/llama-bench -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -ngl 99 -fa 1 -mmp 0 -b 2048 -ub 2048 -p 2048,8192 -n 64 -r 3
```

See [reports/prefill-p0-p3-gfx1151.md](../reports/prefill-p0-p3-gfx1151.md#phase-3-xdna2-npu-co-prefill-prefill-p3-b2b2ca162) for Strix Halo vs Gorgon Halo TDP/PMF measurements and tuning guidance.
