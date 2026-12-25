#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build vk_mulmat_check and vk_logits_check inside a pinned Vulkan build container.
# Requires an explicit container image (with digest or pinned tag) and writes build-info.txt.
set -euo pipefail

usage() {
    cat <<USAGE
usage: build.sh --llama-src DIR --lib-dir DIR --out DIR --image IMAGE

  --llama-src DIR   llama.cpp b13489 source tree (for ggml/include and include headers)
  --lib-dir DIR     directory containing libggml.so, libggml-base.so, libllama.so
  --out DIR         output directory for compiled test binaries (never touches --lib-dir)
  --image IMAGE     pinned container image name/digest (required)
USAGE
    exit "${1:-2}"
}

llama_src='' lib_dir='' out_dir='' image=''
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --llama-src|--lib-dir|--out|--image) [ $# -ge 2 ] || usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    case "$1" in
        --llama-src) llama_src=$2 ;;
        --lib-dir)   lib_dir=$2 ;;
        --out)       out_dir=$2 ;;
        --image)     image=$2 ;;
    esac
    shift 2
done
[ -n "$llama_src" ] && [ -n "$lib_dir" ] && [ -n "$out_dir" ] && [ -n "$image" ] || usage

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
llama_src=$(cd "$llama_src" && pwd)
lib_dir=$(cd "$lib_dir" && pwd)
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

img_id=$(podman image inspect -f '{{.Id}}' "$image")

podman run --rm --userns=keep-id --cpus=4 --security-opt=no-new-privileges \
    -v "$here/src:/harness:ro,Z" \
    -v "$llama_src:/llama:ro,Z" \
    -v "$lib_dir:/libs:ro,Z" \
    -v "$out_dir:/out:Z" \
    -e HOME=/tmp \
    "$image" bash -euc '
        g++-11 -O2 -std=c++17 -Wall -Wextra -pthread \
            -I/llama/ggml/include -I/harness \
            /harness/vk_mulmat_check.cpp \
            -L/libs -Wl,--disable-new-dtags -lggml -lggml-base -lm \
            -o /out/vk_mulmat_check

        g++-11 -O2 -std=c++17 -Wall -Wextra -pthread \
            -I/llama/ggml/include -I/llama/include -I/harness \
            /harness/vk_logits_check.cpp \
            -L/libs -Wl,--disable-new-dtags -lllama -lggml -lggml-base -lm \
            -o /out/vk_logits_check

        ls -la /out/vk_mulmat_check /out/vk_logits_check
    '

{
    echo "image $image"
    echo "image_id $img_id"
    echo "built_utc $(date -u +%FT%TZ)"
    (cd "$here/src" && sha256sum provenance.h vk_mulmat_check.cpp vk_logits_check.cpp)
    (cd "$out_dir" && sha256sum vk_mulmat_check vk_logits_check)
} > "$out_dir/build-info.txt"
echo "built harness binaries in $out_dir (build-info.txt written)"
