#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command correctness check for Vulkan prototype builds.
#
# Usage:
#   check.sh <bin dir> [env settings] [options...]
#
# Positional arguments:
#   <bin dir>         Directory containing llama-server, libllama.so, libggml.so, libggml-vulkan.so
#   [env settings]    Optional space-separated KEY=VAL string (e.g. "GGML_VK_MMV_WIDE=17:2")
#
# Options:
#   --expect SPEC         required when env settings non-empty: "path:lo-hi:types[:M=lo-hi][:K=lo-hi];..."
#   --expect-narrow-exact require N=9..17 columns to match N<=8 bit-for-bit (expected for SPLIT)
#   --expect-width-exact  Require N=9..16 columns to match N=17 bit-for-bit (0 ULP width invariance)
#   --require-bitwise     Require exact bit-for-bit match against stock (e.g. switches off)
#   --tools-dir DIR       Directory containing vk_mulmat_check & vk_logits_check (VK_CHECK_TOOLS_DIR)
#   --model FILE          Target model GGUF (VK_CHECK_MODEL)
#   --model-sha256 HEX    Precomputed SHA-256 of target GGUF (computed via sha256sum if omitted)
#   --draft FILE          Drafter model GGUF (VK_CHECK_DRAFT)
#   --mmproj FILE         Vision mmproj GGUF (VK_CHECK_MMPROJ)
#   --ref-logits FILE     Precomputed VKLOGIT2 FP32 reference logits (VK_CHECK_REF_LOGITS)
#   --stock-ub-dir DIR    Directory with stock per-ub logits_ub*.bin dumps (VK_CHECK_STOCK_UB_DIR)
#   --stock-single FILE   Stock single_product.json for bit-exact hash checks (VK_CHECK_STOCK_SINGLE)
#   --tolerances FILE     Frozen tolerance JSON (default: <script dir>/tolerances.json)
#   --baseline-env STR    Space-separated KEY=VAL for server switch-off baseline (default: "")
#   --prompt-date DATE    Pinned YYYY-MM-DD date passed to server chat template (default: 2026-12-25)
#   --tz TZ               Fixed timezone for launched servers (default: UTC)
#   --gpu-wrapper CMD     Optional wrapper script to acquire GPU lock per phase (VK_CHECK_GPU_WRAPPER)
#   --out-dir DIR         Fresh (empty or non-existent) output directory (required)
#   --port PORT           Loopback port for llama-server (default: 18081)
#   --ubs LIST            Comma-separated micro-batch sizes (default: 1,4,7,8,9,12,16,17)
#   --only STAGE          Run only one stage: single | whole | server | all (emits PARTIAL, never PASS)
#   --corrupt             Test-only: alias for --fault corrupt
#   --fault MODE          Test-only fault: none | corrupt | scale10 | drop_row_dmin | unwritten_col | oob_write
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    sed -n '3,31p' "$0"
    exit "${1:-2}"
}

[ $# -ge 1 ] || usage
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then usage 0; fi

bin_dir=$1; shift
env_settings=""
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
    env_settings=$1; shift
fi

tools_dir=${VK_CHECK_TOOLS_DIR:-"$here/bin"}
model=${VK_CHECK_MODEL:-""}
model_sha256=${VK_CHECK_MODEL_SHA256:-""}
draft=${VK_CHECK_DRAFT:-""}
mmproj=${VK_CHECK_MMPROJ:-""}
ref_logits=${VK_CHECK_REF_LOGITS:-""}
stock_ub_dir=${VK_CHECK_STOCK_UB_DIR:-""}
stock_single=${VK_CHECK_STOCK_SINGLE:-""}
tolerances=${VK_CHECK_TOLERANCES:-"$here/tolerances.json"}
baseline_env=${VK_CHECK_BASELINE_ENV:-""}
prompt_date=${VK_CHECK_PROMPT_DATE:-"2026-12-25"}
tz=${VK_CHECK_TZ:-"UTC"}
gpu_wrapper=${VK_CHECK_GPU_WRAPPER:-""}
out_dir=""
port=${VK_CHECK_PORT:-18081}
ubs="1,4,7,8,9,12,16,17"
only="all"
fault_mode="none"
expect_spec=""
require_bitwise=0
expect_narrow_exact=0
expect_width_exact=0

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --corrupt) fault_mode="corrupt"; shift ;;
        --fault) fault_mode=$2; shift 2 ;;
        --expect) expect_spec=$2; shift 2 ;;
        --expect-narrow-exact) expect_narrow_exact=1; shift ;;
        --expect-width-exact) expect_width_exact=1; shift ;;
        --require-bitwise) require_bitwise=1; shift ;;
        --tools-dir) tools_dir=$2; shift 2 ;;
        --model) model=$2; shift 2 ;;
        --model-sha256) model_sha256=$2; shift 2 ;;
        --draft) draft=$2; shift 2 ;;
        --mmproj) mmproj=$2; shift 2 ;;
        --ref-logits) ref_logits=$2; shift 2 ;;
        --stock-ub-dir) stock_ub_dir=$2; shift 2 ;;
        --stock-single) stock_single=$2; shift 2 ;;
        --tolerances) tolerances=$2; shift 2 ;;
        --baseline-env) baseline_env=$2; shift 2 ;;
        --prompt-date) prompt_date=$2; shift 2 ;;
        --tz) tz=$2; shift 2 ;;
        --gpu-wrapper) gpu_wrapper=$2; shift 2 ;;
        --out-dir) out_dir=$2; shift 2 ;;
        --port) port=$2; shift 2 ;;
        --ubs) ubs=$2; shift 2 ;;
        --only) only=$2; shift 2 ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

# Refuse non-empty env settings without --expect
if [ -n "${env_settings// }" ] && [ -z "$expect_spec" ]; then
    echo "ERROR: non-empty env settings ('$env_settings') require --expect '<path>:<lo>-<hi>:<types>'" >&2
    exit 2
fi

# Require a fresh (non-existent or empty) output directory
[ -n "$out_dir" ] || { echo "ERROR: --out-dir is required and must be empty" >&2; exit 2; }
if [ -e "$out_dir" ] && [ -n "$(ls -A "$out_dir" 2>/dev/null)" ]; then
    echo "ERROR: --out-dir '$out_dir' is not empty; refusing to mix with old results" >&2
    exit 2
fi
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)
bin_dir=$(cd "$bin_dir" && pwd)

# Strip ALL inherited GGML_VK_* variables from this shell
for v in $(env | awk -F= '/^GGML_VK_/ {print $1}'); do
    unset "$v"
done

# Validate env_settings tokens strictly
env_arr=()
if [ -n "${env_settings// }" ]; then
    for tok in $env_settings; do
        [[ "$tok" == *=* ]] || { echo "ERROR: invalid env token '$tok' (missing '=')" >&2; exit 2; }
        env_arr+=("$tok")
    done
fi

# Unique run_id written into every stage output and checked by evaluate.py
run_id=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')

# Full SHA-256 of model GGUF if provided and not precomputed
if [ -n "$model" ] && [ -z "$model_sha256" ]; then
    model_sha256=$(sha256sum "$model" | awk '{print $1}')
fi

run_gpu() {
    if [ -n "$gpu_wrapper" ]; then
        "$gpu_wrapper" "$@"
    else
        "$@"
    fi
}

requested_stages=""
case "$only" in
    all)    requested_stages="single_product,whole_model,server" ;;
    single) requested_stages="single_product" ;;
    whole)  requested_stages="whole_model" ;;
    server) requested_stages="server" ;;
    *) echo "ERROR: invalid --only '$only'" >&2; exit 2 ;;
esac

single_json=""
whole_json=""
server_json=""
pipe_logs=()
stage_rc=0

if [ "$only" = "all" ] || [ "$only" = "single" ]; then
    [ -n "$model" ] && [ -n "$draft" ] || { echo "ERROR: --model and --draft required for single-product check" >&2; exit 2; }
    single_json="$out_dir/single_product.json"
    single_log="$out_dir/single.stderr.log"
    pipe_logs+=("single_product:$single_log")
    cmd=(env "LD_LIBRARY_PATH=$bin_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "GGML_VK_LOG_MUL_MAT=1" "${env_arr[@]}"
         "$tools_dir/vk_mulmat_check" --backend-dir "$bin_dir" --run-id "$run_id"
         --model-gguf "$model" --model-sha256 "$model_sha256" --drafter-gguf "$draft"
         --fault "$fault_mode" --out "$single_json")
    echo "[check.sh] running single-product checks (run_id=$run_id, fault=$fault_mode)..." >&2
    run_gpu "${cmd[@]}" 2> "$single_log" || stage_rc=1
fi

if [ "$only" = "all" ] || [ "$only" = "whole" ]; then
    [ -n "$model" ] && [ -n "$ref_logits" ] && [ -n "$stock_ub_dir" ] || {
        echo "ERROR: --model, --ref-logits, and --stock-ub-dir are required for whole-model check" >&2; exit 2;
    }
    whole_json="$out_dir/whole_model.json"
    IFS=',' read -r -a ub_list <<< "$ubs"
    part_files=()
    batch_groups=()
    if [ "$ubs" = "1,4,7,8,9,12,16,17" ]; then
        batch_groups=("1" "4,7,8,9" "12,16,17")
    elif [[ ",$ubs," == *,1,* ]] && [ "${#ub_list[@]}" -gt 1 ]; then
        rest=$(echo "$ubs" | tr ',' '\n' | grep -v '^1$' | paste -sd,)
        batch_groups=("1" "$rest")
    else
        batch_groups=("$ubs")
    fi
    gidx=0
    for grp in "${batch_groups[@]}"; do
        gidx=$((gidx + 1))
        part="$out_dir/whole_part_${gidx}.json"
        plog="$out_dir/whole_part_${gidx}.stderr.log"
        part_files+=("$part")
        pipe_logs+=("whole_model:$plog")
        grp_fault="none"
        if [ "$fault_mode" = "scale10" ] || [ "$fault_mode" = "drop_row_dmin" ] || [ "$fault_mode" = "drop_tj" ]; then
            grp_fault="$fault_mode"
        elif [ "$fault_mode" = "corrupt" ]; then
            if [[ ",$grp," == *,9,* ]] || [ "${#batch_groups[@]}" -eq 1 ]; then
                grp_fault="corrupt"
            fi
        fi
        cmd=(env "LD_LIBRARY_PATH=$bin_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "GGML_VK_LOG_MUL_MAT=1" "${env_arr[@]}"
             "$tools_dir/vk_logits_check" --backend-dir "$bin_dir" --run-id "$run_id"
             --model "$model" --model-sha256 "$model_sha256"
             --ref "$ref_logits" --stock-ub-dir "$stock_ub_dir"
             --ubs "$grp" --fault "$grp_fault" --out "$part")
        echo "[check.sh] running whole-model logits (ubs=$grp, fault=$grp_fault)..." >&2
        run_gpu "${cmd[@]}" 2> "$plog" || stage_rc=1
    done
    # Merge only if all parts exist
    if python3 -c '
import json, os, sys
out_path = sys.argv[1]
paths = sys.argv[2:]
if not all(os.path.isfile(p) for p in paths):
    sys.exit(1)
parts = [json.load(open(p)) for p in paths]
merged = dict(parts[0])
merged["results"] = [r for p in parts for r in p["results"]]
merged["corrupt_injected"] = any(p.get("corrupt_injected", False) for p in parts)
modes = [p.get("fault_mode", "none") for p in parts if p.get("fault_mode", "none") != "none"]
merged["fault_mode"] = modes[0] if modes else "none"
with open(out_path, "w") as f:
    json.dump(merged, f, indent=2)
    f.flush()
' "$whole_json" "${part_files[@]}"; then
        :
    else
        stage_rc=1
    fi
fi

if [ "$only" = "all" ] || [ "$only" = "server" ]; then
    [ -n "$model" ] && [ -n "$draft" ] && [ -n "$mmproj" ] || {
        echo "ERROR: --model, --draft, and --mmproj required for server check" >&2; exit 2;
    }
    server_json="$out_dir/server.json"
    srv_log_dir="$out_dir/server-logs"
    cmd=(python3 "$here/scripts/server_check.py"
         --server "$bin_dir/llama-server"
         --model "$model" --draft "$draft" --mmproj "$mmproj"
         --port "$port" --run-id "$run_id"
         --prompt-date "$prompt_date" --tz "$tz"
         --baseline-env "$baseline_env" --candidate-env "$env_settings"
         --log-dir "$srv_log_dir" --out "$server_json")
    [ "$fault_mode" = "corrupt" ] && cmd+=(--corrupt)
    echo "[check.sh] running server checks..." >&2
    run_gpu "${cmd[@]}" || stage_rc=1
    for lf in "$srv_log_dir"/draft*_cand.log "$srv_log_dir"/server_multi.log "$srv_log_dir"/server_vision.log; do
        [ -f "$lf" ] && pipe_logs+=("server:$lf")
    done
fi

pipe_logs_csv=$(IFS=,; echo "${pipe_logs[*]}")
summary_json="$out_dir/summary.json"
eval_cmd=(python3 "$here/scripts/evaluate.py"
          --tolerances "$tolerances"
          --run-id "$run_id"
          --requested-stages "$requested_stages"
          --bin-name "$bin_dir"
          --env-settings "$env_settings"
          --pipeline-logs "$pipe_logs_csv"
          --out "$summary_json")
[ -n "$single_json" ] && eval_cmd+=(--single "$single_json")
[ -n "$stock_single" ] && eval_cmd+=(--stock-single "$stock_single")
[ -n "$whole_json" ]  && eval_cmd+=(--whole "$whole_json")
[ -n "$server_json" ] && eval_cmd+=(--server "$server_json")
[ -n "$expect_spec" ] && eval_cmd+=(--expect "$expect_spec")
[ "$require_bitwise" = "1" ] && eval_cmd+=(--require-bitwise)
[ "$expect_narrow_exact" = "1" ] && eval_cmd+=(--expect-narrow-exact)
[ "$expect_width_exact" = "1" ] && eval_cmd+=(--expect-width-exact)
if [ "$only" != "all" ] || [ "$ubs" != "1,4,7,8,9,12,16,17" ]; then
    eval_cmd+=(--allow-partial)
fi

eval_rc=0
"${eval_cmd[@]}" || eval_rc=$?

[ -f "$summary_json" ] && cat "$summary_json"
if [ "$stage_rc" -ne 0 ] || [ "$eval_rc" -ne 0 ]; then
    echo "[check.sh] RESULT: FAIL (summary: $summary_json)" >&2
    exit 1
fi
status=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$summary_json")
echo "[check.sh] RESULT: $status (summary: $summary_json)" >&2
[ "$status" = "PASS" ] || [ "$status" = "PARTIAL" ]
