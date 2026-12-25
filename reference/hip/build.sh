#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build the two test programs of reference/ for the HIP backend: the sources of ../src with harness-hip.patch.
# usage: build.sh LLAMA_SRC LIB_DIR OUT_DIR IMAGE   (b13489 source tree, output of packaging/hip/build.sh, new directory, build image)
set -euo pipefail
[ $# = 4 ] || { sed -n '3,4p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); mkdir -p "$3/src"; src=$(cd "$1" && pwd) lib=$(cd "$2" && pwd) out=$(cd "$3" && pwd)
cp "$here"/../src/* "$here/harness-hip.patch" "$out/src/"
podman run --rm --userns=keep-id --cpus=4 --security-opt=no-new-privileges -e HOME=/tmp \
    -v "$src:/llama:ro,Z" -v "$lib:/libs:ro,Z" -v "$out:/out:Z" "$4" bash -euc '
    patch -s -d /out/src -p1 < /out/src/harness-hip.patch
    for t in vk_mulmat_check vk_logits_check; do
        g++-11 -O2 -std=c++17 -Wall -Wextra -Wno-unused-function -pthread -DCHECK_HIP -I/llama/ggml/include -I/llama/include -I/out/src "/out/src/$t.cpp" \
            -L/libs -Wl,--disable-new-dtags -Wl,--allow-shlib-undefined -lllama -lggml -lggml-base -lm -o "/out/$t" & p="${p:-} $!"
    done; for q in $p; do wait $q; done'
(cd "$out" && sha256sum src/* vk_mulmat_check vk_logits_check > build-info.txt; echo "image $(podman image inspect -f '{{.Id}}' "$4")" >> build-info.txt)
echo "built $out"
