#!/usr/bin/env bash
# Build llama.cpp with the Vulkan backend in a pinned container, with optional patches.
# Needs git and rootless podman. Uses no GPU and installs nothing on the host.
set -euo pipefail

usage() {
    cat <<USAGE
usage: build.sh --out DIR [--patches DIR] [--work DIR] [--jobs N] [--commit SHA --build-number N]

  --out DIR       receives the binaries, libraries and build-info.txt; its previous content is replaced
  --patches DIR   *.patch files, applied in name order; without it the build is stock
  --work DIR      source, build and compiler cache (default: ./work); keep it for incremental builds
  --jobs N        parallel compile jobs and CPU limit of the container (default: 8)
USAGE
    exit "${1:-2}"
}

repo=https://github.com/ggml-org/llama.cpp
commit=b4db4ebf88c515e9d525c4065748741e0912e829
number=13489
out='' patches='' work=./work jobs=8
targets=(llama-server llama-bench llama-perplexity test-backend-ops)

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --out|--patches|--work|--jobs|--commit|--build-number) [ $# -ge 2 ] || usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
    case "$1" in
        --out) out=$2 ;; --patches) patches=$2 ;; --work) work=$2 ;;
        --jobs) jobs=$2 ;; --commit) commit=$2 ;; --build-number) number=$2 ;;
    esac
    shift 2
done
[ -n "$out" ] || usage

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$work"/{build,ccache} "$out"
work=$(cd "$work" && pwd); out=$(cd "$out" && pwd)
if [ -n "$(ls -A "$out")" ] && [ ! -e "$out/build-info.txt" ]; then
    echo "$out is not empty and was not made by this script" >&2; exit 1
fi
exec 9> "$work/lock"; flock 9

# Source. The patched tree is assembled in a separate index, and git then rewrites only the files
# that differ from the last build. Unchanged files keep their time stamps, so rebuilds stay short.
src=$work/src
if [ ! -d "$src/.git" ]; then git init -q "$src"; fi
git -C "$src" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$src" fetch -q --depth 1 "$repo" "$commit"
export GIT_INDEX_FILE=$work/patched.index
rm -f "$GIT_INDEX_FILE"
git -C "$src" read-tree "$commit"
applied=()
if [ -n "$patches" ]; then
    patches=$(cd "$patches" && pwd)
    for p in "$patches"/*.patch; do
        [ -e "$p" ] || { echo "no *.patch in $patches" >&2; exit 1; }
        git -C "$src" apply --cached --whitespace=nowarn "$p"
        applied+=("$(sha256sum "$p" | cut -d' ' -f1)  $(basename "$p")")
    done
fi
tree=$(git -C "$src" write-tree)
unset GIT_INDEX_FILE
git -C "$src" read-tree --reset -u "$tree"
git -C "$src" clean -qfdx

image=localhost/llama-vulkan-build:$(sha256sum "$here/Containerfile" | cut -c1-12)
podman image exists "$image" || podman build -t "$image" -f "$here/Containerfile" "$here"

# Options of the release job, except: tests on (test-backend-ops), and the web page and the
# llama-connect tool off, because both download prebuilt files. Neither touches inference.
podman run --rm --userns=keep-id --cpus="$jobs" --security-opt=no-new-privileges \
    -v "$src:/src:ro,Z" -v "$work/build:/build:Z" -v "$work/ccache:/ccache:Z" \
    -e CCACHE_DIR=/ccache -e HOME=/tmp -e JOBS="$jobs" -e NUMBER="$number" -e COMMIT="${commit:0:9}" \
    "$image" bash -euc '
        cmake -S /src -B /build -G Ninja \
            -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
            -DCMAKE_INSTALL_RPATH="\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
            -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_VULKAN=ON \
            -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
            -DGGML_RPC=ON -DLLAMA_CONNECT=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
            -DLLAMA_BUILD_NUMBER="$NUMBER" -DLLAMA_BUILD_COMMIT="$COMMIT" 2>&1 | tee /build/configure.log
        cmake --build /build --config Release -j "$JOBS" --target "$@"
        cp /toolchain.txt /build/toolchain.txt
    ' bash "${targets[@]}"

find "$out" -mindepth 1 -delete
for t in "${targets[@]}"; do cp -a "$work/build/bin/$t" "$out/"; done
cp -a "$work"/build/bin/*.so* "$out/"
cp "$work/build/configure.log" "$work/build/toolchain.txt" "$src/LICENSE" "$out/"
{
    echo "source $repo $commit"
    echo "tree $tree"
    echo "image $(podman image inspect -f '{{.Id}}' "$image")"
    echo "base $(sed -n 's/^FROM //p' "$here/Containerfile")"
    printf 'patch %s\n' "${applied[@]:-none}"
    (cd "$out" && find . -type f ! -name build-info.txt ! -name configure.log -print0 | sort -z | xargs -0 sha256sum)
} > "$out/build-info.txt"
echo "done: $out (tree ${tree:0:12}, ${#applied[@]} patches)"
