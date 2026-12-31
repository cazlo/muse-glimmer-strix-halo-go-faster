#!/usr/bin/env bash
# Build XDNA2 (NPU2) W4A4 G=256 xclbins + instruction streams + XRT host shim from source.
#
# Prerequisites:
#   - Python venv with mlir-aie and llvm-aie (Peano) installed (pass VENV=/path/to/venv or activate it)
#   - XRT headers & libxrt_coreutil.so.2 (e.g. /opt/xilinx/xrt or system /usr/include/xrt + /usr/lib)
#   - xclbinutil on PATH (provided by XRT, e.g. /opt/xilinx/xrt/bin or /usr/bin)
#
# Usage:
#   ./build.sh [OUT_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$(realpath -m "${1:-${SCRIPT_DIR}/build-out}")"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/glimmer-npu-build.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

mkdir -p "$OUT_DIR"

if [ -n "${VENV:-}" ] && [ -f "${VENV}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

SP="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
export PYTHONPATH="${SP}/mlir_aie/python:${PYTHONPATH:-}"
export PATH="${SP}/mlir_aie/bin:${SP}/llvm-aie/bin:/opt/xilinx/xrt/bin:${PATH}"

PEANO="${SP}/llvm-aie/bin/clang++"
if [ ! -x "$PEANO" ]; then
    echo "error: Peano clang++ not found at $PEANO (install llvm-aie in active Python venv)" >&2
    exit 1
fi

echo "=== 1. Compiling AIE2P kernel object (mm_iu4_g256_2048.o) ==="
"$PEANO" -O2 -std=c++20 --target=aie2p-none-unknown-elf \
    -I"${SP}/mlir_aie/include" \
    -c "${SCRIPT_DIR}/mm_iu4_g256_2048.cc" \
    -o "${WORK_DIR}/mm_iu4_g256_2048.o"

echo "=== 2. Generating & compiling XDNA2 xclbins + instruction streams ==="
for cfg in "gate_up_256_iu4 6656 19968" "down_256_iu4 19968 6656"; do
    # shellcheck disable=SC2086
    set -- $cfg
    NAME="$1"; K="$2"; N="$3"
    echo "--- ${NAME} (M=256, K=${K}, N=${N}) ---"
    python3 "${SCRIPT_DIR}/gen_iu4_2048.py" -K "$K" -N "$N" \
        --obj "${WORK_DIR}/mm_iu4_g256_2048.o" > "${WORK_DIR}/${NAME}.mlir"
    mkdir -p "${WORK_DIR}/build_${NAME}"
    (
        cd "${WORK_DIR}/build_${NAME}"
        aiecc.py --no-aiesim --no-xchesscc --no-xbridge --peano "${SP}/llvm-aie" \
            --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
            --alloc-scheme=basic-sequential \
            --xclbin-name="${OUT_DIR}/${NAME}.xclbin" \
            --npu-insts-name="${OUT_DIR}/${NAME}_insts.bin" \
            "${WORK_DIR}/${NAME}.mlir"
    )
done

echo "=== 3. Building XRT host shim (libglimmer_npu_xdna2.so) ==="
XRT_INC="${XRT_INC:-}"
if [ -z "$XRT_INC" ]; then
    for d in /opt/xilinx/xrt/include /usr/include/xrt /usr/include; do
        if [ -f "${d}/xrt/xrt_bo.h" ]; then XRT_INC="$d"; break; fi
    done
fi
XRT_LIB="${XRT_LIB:-}"
if [ -z "$XRT_LIB" ]; then
    for d in /opt/xilinx/xrt/lib /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
        if [ -f "${d}/libxrt_coreutil.so.2" ]; then XRT_LIB="${d}/libxrt_coreutil.so.2"; break; fi
    done
fi
if [ -z "$XRT_INC" ] || [ -z "$XRT_LIB" ]; then
    echo "error: XRT headers (xrt/xrt_bo.h) or libxrt_coreutil.so.2 not found; set XRT_INC and XRT_LIB" >&2
    exit 1
fi

g++ -O3 -std=c++17 -fPIC -shared "${SCRIPT_DIR}/glimmer_npu_xdna2.cpp" \
    -I"$XRT_INC" "$XRT_LIB" \
    -Wl,-rpath,"$(dirname "$XRT_LIB")":/xrt-lib \
    -o "${OUT_DIR}/libglimmer_npu_xdna2.so"

echo "=== Done! Artifacts in ${OUT_DIR} ==="
ls -lh "${OUT_DIR}/gate_up_256_iu4.xclbin" "${OUT_DIR}/gate_up_256_iu4_insts.bin" \
       "${OUT_DIR}/down_256_iu4.xclbin"    "${OUT_DIR}/down_256_iu4_insts.bin" \
       "${OUT_DIR}/libglimmer_npu_xdna2.so"
