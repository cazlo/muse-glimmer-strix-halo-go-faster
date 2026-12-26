#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Pre-registered HIP code follow-up runner (k-prereg).
#
# Runs five 2,040-token code texts through:
#   1) FP32 stock Vulkan reference (ub=8)
#   2) Stock HIP at ub=3         (first and immediately adjacent to packed ub=3)
#   3) Packed HIP at ub=3        (immediately adjacent to stock ub=3)
#   4) Stock HIP at ub=8,9,16
#   5) Packed HIP at ub=4,8,9,16
#
# Every GPU invocation holds gpu.lock (exclusive) and build.lock (shared) for under 5 minutes
# via watch.py with a per-part --stall limit sized for 85-120 ms/step silent forward time:
#   - ref ub=8          (255 steps, ~31-45s silent):  --stall 120 --timeout 270
#   - stock ub=3        (680 steps, ~63-92s silent):  --stall 150 --timeout 270
#   - packed ub=3       (680 steps, ~58-97s silent):  --stall 150 --timeout 270
#   - stock ub=8,9,16   (608 steps, max ub=8 ~46s):   --stall 100 --timeout 270
#   - packed ub=4,8,9,16 (1118 steps, max ub=4 ~76s): --stall 130 --timeout 270
#
# Per-position TSV extraction & cross-check run on CPU outside gpu.lock.
#
# Usage:
#   run.sh --stock-vk-dir DIR --vk-tools-dir DIR \
#          --stock-hip-dir DIR --packed-hip-dir DIR --hip-tools-dir DIR \
#          --model FILE --watch FILE --out-dir DIR [options...]
#
# Options:
#   --prereg FILE       Path to frozen prereg.json (default: <script_dir>/prereg.json)
#   --model-sha256 HEX  Precomputed SHA-256 of target GGUF (computed once if omitted)
#   --packed-env STR    Space-separated env for packed kernel (default: "GGML_HIP_GLIMMER_Q4K=1")
#   --gpu-lock FILE     Exclusive GPU lock path (default: $HOME/glimmer-kernels/gpu.lock)
#   --build-lock FILE   Shared build lock path (default: $HOME/glimmer-kernels/build.lock)
#   --lemonade-url URL  Lemonade API base URL for unload/reload check (default: http://127.0.0.1:13305/api/v1)
#   --no-lemonade       Skip Lemonade unload/health checks
#   --keep-bins         Keep 1.65 GB VKLOGIT2 binary dumps (default: delete after verified TSV extraction)
#   --pieces CSV        Comma-separated piece IDs to run (default: all 5 from prereg.json)
#   --skip-eval         Do not invoke evaluate.py at the end
#   --dry-run           Print planned GPU parts, timeouts, and commands without running
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    sed -n '22,42p' "$0"
    exit "${1:-2}"
}

stock_vk_dir=""
vk_tools_dir=""
stock_hip_dir=""
packed_hip_dir=""
hip_tools_dir=""
model=""
model_sha256=""
watch_py=""
out_dir=""
prereg="$here/prereg.json"
packed_env="GGML_HIP_GLIMMER_Q4K=1"
gpu_lock="${HOME}/glimmer-kernels/gpu.lock"
build_lock="${HOME}/glimmer-kernels/build.lock"
lemonade_url="http://127.0.0.1:13305/api/v1"
use_lemonade=1
keep_bins=0
pieces_csv=""
skip_eval=0
dry_run=0

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --stock-vk-dir) stock_vk_dir=$2; shift 2 ;;
        --vk-tools-dir) vk_tools_dir=$2; shift 2 ;;
        --stock-hip-dir) stock_hip_dir=$2; shift 2 ;;
        --packed-hip-dir) packed_hip_dir=$2; shift 2 ;;
        --hip-tools-dir) hip_tools_dir=$2; shift 2 ;;
        --model) model=$2; shift 2 ;;
        --model-sha256) model_sha256=$2; shift 2 ;;
        --watch) watch_py=$2; shift 2 ;;
        --out-dir) out_dir=$2; shift 2 ;;
        --prereg) prereg=$2; shift 2 ;;
        --packed-env) packed_env=$2; shift 2 ;;
        --gpu-lock) gpu_lock=$2; shift 2 ;;
        --build-lock) build_lock=$2; shift 2 ;;
        --lemonade-url) lemonade_url=$2; shift 2 ;;
        --no-lemonade) use_lemonade=0; shift ;;
        --keep-bins) keep_bins=1; shift ;;
        --pieces) pieces_csv=$2; shift 2 ;;
        --skip-eval) skip_eval=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage 2 ;;
    esac
done

for req_name in stock_vk_dir vk_tools_dir stock_hip_dir packed_hip_dir hip_tools_dir model watch_py out_dir; do
    if [ -z "${!req_name}" ]; then
        echo "ERROR: --${req_name//_/-} is required" >&2
        exit 2
    fi
done

[ -f "$prereg" ] || { echo "ERROR: prereg.json not found: $prereg" >&2; exit 2; }
prereg_dir=$(cd "$(dirname "$prereg")" && pwd)
texts_dir="$prereg_dir/texts"

# Verify prereg.json and all text hashes BEFORE any GPU work.
python3 - "$prereg" "$texts_dir" <<'PY'
import hashlib, json, os, sys
prereg_path, texts_dir = sys.argv[1], sys.argv[2]
p = json.load(open(prereg_path, "r", encoding="utf-8"))
h_comb = hashlib.sha256()
for item in p["pieces"]:
    fp = os.path.join(texts_dir, item["file"])
    if not os.path.isfile(fp):
        sys.exit(f"ERROR: missing text file {fp}")
    sha = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    if sha != item["sha256"]:
        sys.exit(f"ERROR: text sha256 mismatch for {item['file']}: {sha} != {item['sha256']}")
    h_comb.update(f"{item['file']}:{sha}\n".encode("utf-8"))
if h_comb.hexdigest() != p["combined_texts_sha256"]:
    sys.exit("ERROR: combined_texts_sha256 mismatch")
prereg_sha = hashlib.sha256(open(prereg_path, "rb").read()).hexdigest()
print(f"[k-prereg] verified prereg.json ({prereg_sha}) and {len(p['pieces'])} texts", file=sys.stderr)
PY

# Strip ALL inherited GPU backend env variables so runs cannot inherit stale knobs.
for v in $(env | awk -F= '/^(GGML_VK_|GGML_HIP_|GGML_CUDA_|HIP_LAUNCH_BLOCKING|AMD_LOG_LEVEL)/ {print $1}'); do
    unset "$v"
done

packed_env_arr=()
for tok in $packed_env; do
    [[ "$tok" == *=* ]] || { echo "ERROR: invalid --packed-env token '$tok'" >&2; exit 2; }
    packed_env_arr+=("$tok")
done

if [ "$dry_run" = "0" ]; then
    [ -x "$vk_tools_dir/vk_logits_check" ] || { echo "ERROR: missing executable $vk_tools_dir/vk_logits_check" >&2; exit 2; }
    [ -x "$hip_tools_dir/vk_logits_check" ] || { echo "ERROR: missing executable $hip_tools_dir/vk_logits_check" >&2; exit 2; }
    [ -f "$model" ] || { echo "ERROR: missing model $model" >&2; exit 2; }
    [ -f "$watch_py" ] || { echo "ERROR: missing watch.py $watch_py" >&2; exit 2; }
    if [ -e "$out_dir" ] && [ -n "$(ls -A "$out_dir" 2>/dev/null)" ]; then
        echo "ERROR: --out-dir '$out_dir' is not empty; refusing to mix with old results" >&2
        exit 2
    fi
    mkdir -p "$out_dir/json" "$out_dir/perpos" "$out_dir/logs" "$out_dir/watch" "$out_dir/tmp"
    out_dir=$(cd "$out_dir" && pwd)
    if [ -z "$model_sha256" ]; then
        model_sha256=$(sha256sum "$model" | awk '{print $1}')
    fi
else
    [ -z "$model_sha256" ] && model_sha256="DRYRUN_MODEL_SHA256"
fi

run_id=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')

# Extract piece list (id, file, target_tokens) from prereg.json in frozen order.
mapfile -t piece_lines < <(python3 - "$prereg" "$pieces_csv" <<'PY'
import json, sys
p = json.load(open(sys.argv[1], "r", encoding="utf-8"))
wanted = set(x for x in sys.argv[2].split(",") if x)
for item in p["pieces"]:
    if not wanted or item["id"] in wanted:
        print(f"{item['id']}\t{item['file']}\t{item['target_tokens']}")
PY
)

[ "${#piece_lines[@]}" -gt 0 ] || { echo "ERROR: no pieces selected" >&2; exit 2; }

lemonade_loaded() {
    curl -s "$lemonade_url/health" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(*[(m["model_name"], m["pid"], m["is_busy"]) for m in d.get("all_models_loaded", [])])
' 2>/dev/null || true
}

# Run one bounded GPU job under exclusive gpu.lock + shared build.lock + watch.py.
run_gpu_part() {
    local label=$1
    local stall_s=$2
    local timeout_s=$3
    local stderr_log=$4
    local progress_dir=$5
    shift 5

    if [ "$dry_run" = "1" ]; then
        printf '[dry-run] %-24s stall=%3ss timeout=%3ss progress=(%s, %s)\n          cmd:' \
            "$label" "$stall_s" "$timeout_s" "$stderr_log" "$progress_dir"
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi

    mkdir -p "$(dirname "$stderr_log")" "$progress_dir" "$(dirname "$gpu_lock")" "$(dirname "$build_lock")"
    : > "$stderr_log"
    printf '%s\t%s\n' "$label" "$(uptime -s)" >> "$out_dir/boots.log"

    (
        exec 8>"$gpu_lock"
        flock 8
        exec 9>"$build_lock"
        flock -s 9

        if [ "$use_lemonade" = "1" ]; then
            local loaded_before
            loaded_before=$(lemonade_loaded)
            echo "# [$label] start $(date -u +%FT%TZ) lemonade_before: $loaded_before" >&2
            if echo "$loaded_before" | grep -q "Muse-Glimmer-1.5-30B-GGUF"; then
                curl -s -X POST -H 'Content-Type: application/json' \
                    -d '{"model_name":"Muse-Glimmer-1.5-30B-GGUF"}' \
                    "$lemonade_url/unload" >&2 || true
                echo >&2
            fi
        fi

        local rc=0
        python3 "$watch_py" \
            --timeout "$timeout_s" \
            --stall "$stall_s" \
            --progress "$stderr_log" \
            --progress "$progress_dir" \
            --state "$out_dir/watch" \
            -- bash -c 'exec "$@" 2>>"$0"' "$stderr_log" "$@" 8>&- 9>&- || rc=$?

        if [ "$use_lemonade" = "1" ]; then
            local loaded_after
            loaded_after=$(lemonade_loaded)
            echo "# [$label] end   $(date -u +%FT%TZ) rc=$rc lemonade_after: $loaded_after" >&2
            if echo "$loaded_after" | grep -q "Muse-Glimmer-1.5-30B-GGUF"; then
                echo "ERROR: [$label] Glimmer reloaded in Lemonade during GPU run" >&2
                exit 97
            fi
        fi

        exit "$rc"
    )
}

extract_and_verify() {
    local pid=$1
    local build=$2
    local ub=$3
    local ref_bin=$4
    local cand_bin=$5
    local json_file=$6
    local out_tsv="$out_dir/perpos/$pid/${build}_ub${ub}.tsv"

    if [ "$dry_run" = "1" ]; then
        echo "[dry-run] extract_perpos   $pid $build ub=$ub -> $out_tsv (verify vs $json_file)"
        return 0
    fi

    python3 "$here/extract_perpos.py" \
        --ref "$ref_bin" \
        --cand "$cand_bin" \
        --out "$out_tsv" \
        --check-json "$json_file" \
        --ub "$ub" > /dev/null

    if [ "$keep_bins" = "0" ]; then
        rm -f "$cand_bin"
    fi
}

ref_env=(
    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1"
    "GGML_VK_DISABLE_COOPMAT=1"
    "GGML_VK_DISABLE_COOPMAT2=1"
    "GGML_VK_DISABLE_F16=1"
)

for line in "${piece_lines[@]}"; do
    IFS=$'\t' read -r pid pfile target_toks <<< "$line"
    text_path="$texts_dir/$pfile"
    ref_dir="$out_dir/tmp/$pid/ref"
    ref_bin="$ref_dir/ref_logits.bin"
    s_dump="$out_dir/tmp/$pid/stock"
    p_dump="$out_dir/tmp/$pid/packed"
    jdir="$out_dir/json/$pid"
    ldir="$out_dir/logs/$pid"
    [ "$dry_run" = "0" ] && mkdir -p "$ref_dir" "$s_dump" "$p_dump" "$jdir" "$ldir" "$out_dir/perpos/$pid"

    # Part 0: FP32 Vulkan reference at ub=8 (255 steps; stall=120s, timeout=270s)
    run_gpu_part "${pid}:ref_ub8" 120 270 "$ldir/ref_ub8.stderr.log" "$ref_dir" \
        env "LD_LIBRARY_PATH=$stock_vk_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${ref_env[@]}" \
        "$vk_tools_dir/vk_logits_check" \
        --backend-dir "$stock_vk_dir" --run-id "$run_id" \
        --model "$model" --model-sha256 "$model_sha256" \
        --texts "$text_path" --max-tokens "$target_toks" \
        --ub 8 --dump-ref "$ref_bin"

    # Part 1: Stock HIP at ub=3 FIRST (680 steps; ~63-92s silent -> stall=150s, timeout=270s)
    run_gpu_part "${pid}:stock_ub3" 150 270 "$ldir/stock_ub3.stderr.log" "$s_dump" \
        env "LD_LIBRARY_PATH=$stock_hip_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$hip_tools_dir/vk_logits_check" \
        --backend-dir "$stock_hip_dir" --run-id "$run_id" \
        --model "$model" --model-sha256 "$model_sha256" \
        --ref "$ref_bin" --ubs 3 \
        --dump-ub-dir "$s_dump" --out "$jdir/stock_ub3.json"

    # Part 2: Packed HIP at ub=3 IMMEDIATELY NEXT TO stock ub=3 (680 steps -> stall=150s, timeout=270s)
    run_gpu_part "${pid}:packed_ub3" 150 270 "$ldir/packed_ub3.stderr.log" "$p_dump" \
        env "LD_LIBRARY_PATH=$packed_hip_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${packed_env_arr[@]}" \
        "$hip_tools_dir/vk_logits_check" \
        --backend-dir "$packed_hip_dir" --run-id "$run_id" \
        --model "$model" --model-sha256 "$model_sha256" \
        --ref "$ref_bin" --ubs 3 \
        --dump-ub-dir "$p_dump" --out "$jdir/packed_ub3.json"

    # Extract & verify ub=3 per-position TSVs on CPU (outside gpu.lock) and free their 1.65 GB dumps
    extract_and_verify "$pid" "stock" 3 "$ref_bin" "$s_dump/logits_ub3.bin" "$jdir/stock_ub3.json"
    extract_and_verify "$pid" "packed" 3 "$ref_bin" "$p_dump/logits_ub3.bin" "$jdir/packed_ub3.json"

    # Part 3: Stock HIP at ub=8,9,16 (608 steps; max single ub=8 ~46s silent -> stall=100s, timeout=270s)
    run_gpu_part "${pid}:stock_ub8_9_16" 100 270 "$ldir/stock_ub8_9_16.stderr.log" "$s_dump" \
        env "LD_LIBRARY_PATH=$stock_hip_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "$hip_tools_dir/vk_logits_check" \
        --backend-dir "$stock_hip_dir" --run-id "$run_id" \
        --model "$model" --model-sha256 "$model_sha256" \
        --ref "$ref_bin" --ubs 8,9,16 \
        --dump-ub-dir "$s_dump" --out "$jdir/stock_ub8_9_16.json"

    for ub in 8 9 16; do
        extract_and_verify "$pid" "stock" "$ub" "$ref_bin" "$s_dump/logits_ub${ub}.bin" "$jdir/stock_ub8_9_16.json"
    done

    # Part 4: Packed HIP at ub=4,8,9,16 (1118 steps; max single ub=4 ~76s silent -> stall=130s, timeout=270s)
    run_gpu_part "${pid}:packed_ub4_8_9_16" 130 270 "$ldir/packed_ub4_8_9_16.stderr.log" "$p_dump" \
        env "LD_LIBRARY_PATH=$packed_hip_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${packed_env_arr[@]}" \
        "$hip_tools_dir/vk_logits_check" \
        --backend-dir "$packed_hip_dir" --run-id "$run_id" \
        --model "$model" --model-sha256 "$model_sha256" \
        --ref "$ref_bin" --ubs 4,8,9,16 \
        --dump-ub-dir "$p_dump" --out "$jdir/packed_ub4_8_9_16.json"

    for ub in 4 8 9 16; do
        extract_and_verify "$pid" "packed" "$ub" "$ref_bin" "$p_dump/logits_ub${ub}.bin" "$jdir/packed_ub4_8_9_16.json"
    done

    if [ "$dry_run" = "0" ] && [ "$keep_bins" = "0" ]; then
        rm -rf "$out_dir/tmp/$pid"
    fi
done

if [ "$dry_run" = "1" ]; then
    echo "[dry-run] evaluate.py --prereg $prereg --run-dir $out_dir --out $out_dir/verdict.json"
    exit 0
fi

if [ "$skip_eval" = "0" ]; then
    python3 "$here/evaluate.py" \
        --prereg "$prereg" \
        --run-dir "$out_dir" \
        --texts-dir "$texts_dir" \
        --out "$out_dir/verdict.json"
fi
