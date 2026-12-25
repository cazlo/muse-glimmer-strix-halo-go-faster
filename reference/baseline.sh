#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Measure the stock build on this machine and derive the limits for check.sh from it.
# usage: baseline.sh STOCK_DIR TOOLS_DIR TARGET.gguf DRAFTER.gguf OUT_DIR [--machine NAME --driver NAME]
#   STOCK_DIR  unpatched b13489 from packaging/vulkan/build.sh
#   TOOLS_DIR  vk_mulmat_check and vk_logits_check from reference/build.sh
#   OUT_DIR    must not exist; receives ref_logits.bin, stock-ubs/, single_stock.json and tolerances.json (about 17 GB)
set -euo pipefail
[ $# -ge 5 ] || { sed -n '3,7p' "$0"; exit 2; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
stock=$(cd "$1" && pwd) tools=$(cd "$2" && pwd) target=$3 drafter=$4 out=$5; shift 5
[ ! -e "$out" ] || { echo "ERROR: $out exists" >&2; exit 2; }
mkdir -p "$out/stock-ubs" "$out/repeat"
for v in $(env | awk -F= '/^GGML_VK_/ {print $1}'); do unset "$v"; done
export LD_LIBRARY_PATH=$stock
sha=$(sha256sum "$target" | cut -d' ' -f1)
logits() { "$tools/vk_logits_check" --backend-dir "$stock" --model "$target" --model-sha256 "$sha" "$@"; }
t=$here/texts

# Reference: stock shaders in FP32, no activation rounding
GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_COOPMAT2=1 GGML_VK_DISABLE_F16=1 \
    logits --texts "$t/code.txt,$t/reasoning.txt,$t/prose.txt" --ub 8 --dump-ref "$out/ref_logits.bin"
# Stock at every row count, and once more at 8 rows to show that it repeats
logits --ref "$out/ref_logits.bin" --dump-ub-dir "$out/stock-ubs" --out "$out/whole_stock.json"
logits --ref "$out/ref_logits.bin" --ubs 8 --dump-ub-dir "$out/repeat" --out "$out/repeat.json"
"$tools/vk_logits_check" --compare-files "$out/stock-ubs/logits_ub8.bin" "$out/stock-ubs/logits_ub16.bin" --out "$out/stock_8_vs_16.json"
"$tools/vk_logits_check" --compare-files "$out/stock-ubs/logits_ub8.bin" "$out/repeat/logits_ub8.bin" --out "$out/stock_repeat.json"
"$tools/vk_mulmat_check" --backend-dir "$stock" --model-gguf "$target" --model-sha256 "$sha" --drafter-gguf "$drafter" --out "$out/single_stock.json"

python3 "$here/scripts/calibrate.py" --single-stock "$out/single_stock.json" --whole-stock "$out/whole_stock.json" \
    --stock-8-vs-16 "$out/stock_8_vs_16.json" --stock-repeat "$out/stock_repeat.json" --stock-ub-dir "$out/stock-ubs" \
    --expected-stock-vk-sha256 "$(sha256sum "$stock/libggml-vulkan.so" | cut -d' ' -f1)" \
    --expected-stock-llama-sha256 "$(sha256sum "$stock/libllama.so" | cut -d' ' -f1)" --out "$out/tolerances.json" "$@"
