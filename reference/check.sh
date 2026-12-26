#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One-command correctness check for Vulkan and HIP builds.
#
# Usage:
#   check.sh <bin dir> [env settings] [options...]
#
# Positional arguments:
#   <bin dir>         Directory containing llama-server, libllama.so, libggml.so, and libggml-vulkan.so or libggml-hip.so
#   [env settings]    Optional space-separated KEY=VAL string (e.g. "GGML_VK_MMV_WIDE=17:2" or "GGML_HIP_GLIMMER_Q4K=1")
#
# Options:
#   --backend NAME        Backend: auto | vulkan | hip (default: auto, detects libggml-hip.so / hip-1 tolerances)
#   --hip                 Shorthand for --backend hip
#   --expect SPEC         Vulkan: required when env settings non-empty ("path:lo-hi:types[:M=lo-hi][:K=lo-hi];...")
#                         HIP: optional (e.g. "glimmer_q4k" to require ggml_glimmer_q4k_stats dispatched > 0)
#   --expect-narrow-exact Require N=9..17 columns to match N<=8 bit-for-bit (expected for SPLIT)
#   --expect-width-exact  Require N=9..16 columns to match N=17 bit-for-bit (0 ULP width invariance)
#   --require-bitwise     Require exact bit-for-bit match against stock (e.g. switches off)
#   --tools-dir DIR       Directory containing vk_mulmat_check & vk_logits_check (VK_CHECK_TOOLS_DIR)
#   --model FILE          Target model GGUF (VK_CHECK_MODEL)
#   --model-sha256 HEX    Precomputed SHA-256 of target GGUF (computed via sha256sum if omitted)
#   --draft FILE          Drafter model GGUF (VK_CHECK_DRAFT)
#   --mmproj FILE         Vision mmproj GGUF (VK_CHECK_MMPROJ)
#   --ref-logits FILE     Precomputed VKLOGIT2 FP32 reference logits (VK_CHECK_REF_LOGITS)
#   --stock-ub-dir DIR    Directory with stock per-ub logits_ub*.bin dumps (VK_CHECK_STOCK_UB_DIR; optional for HIP)
#   --stock-single FILE   Stock single_product.json for bit-exact hash checks (VK_CHECK_STOCK_SINGLE)
#   --tolerances FILE     Frozen tolerance JSON (default: tolerances.json for Vulkan, hip/tolerances-hip.json for HIP)
#   --baseline-env STR    Space-separated KEY=VAL for server switch-off baseline (default: "")
#   --prompt-date DATE    Pinned YYYY-MM-DD date passed to server chat template (default: 2026-12-25)
#   --tz TZ               Fixed timezone for launched servers (default: UTC)
#   --gpu-wrapper CMD     Optional wrapper script to acquire GPU lock per phase (VK_CHECK_GPU_WRAPPER)
#   --out-dir DIR         Fresh (empty or non-existent) output directory (required)
#   --port PORT           Loopback port for llama-server (default: 18081)
#   --ubs LIST            Comma-separated micro-batch sizes (default: 1,4,7,8,9,12,16,17 Vulkan; 1,2,3,4,7,8,9,12,16,17 HIP)
#   --only STAGE          Run only one stage: single | whole | server | all (emits PARTIAL, never PASS)
#   --corrupt             Test-only: alias for --fault corrupt
#   --fault MODE          Test-only fault: none | corrupt | scale10 | drop_row_dmin | unwritten_col | oob_write
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    sed -n '3,36p' "$0"
    exit "${1:-2}"
}

[ $# -ge 1 ] || usage
if [ "$1" = "-h" ] || [ "$1" = "--help" ]; then usage 0; fi

bin_dir=$1; shift
env_settings=""
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
    env_settings=$1; shift
fi

backend="auto"
tools_dir=${VK_CHECK_TOOLS_DIR:-""}
model=${VK_CHECK_MODEL:-""}
model_sha256=${VK_CHECK_MODEL_SHA256:-""}
draft=${VK_CHECK_DRAFT:-""}
mmproj=${VK_CHECK_MMPROJ:-""}
ref_logits=${VK_CHECK_REF_LOGITS:-""}
stock_ub_dir=${VK_CHECK_STOCK_UB_DIR:-""}
stock_single=${VK_CHECK_STOCK_SINGLE:-""}
tolerances=${VK_CHECK_TOLERANCES:-""}
baseline_env=${VK_CHECK_BASELINE_ENV:-""}
prompt_date=${VK_CHECK_PROMPT_DATE:-"2026-12-25"}
tz=${VK_CHECK_TZ:-"UTC"}
gpu_wrapper=${VK_CHECK_GPU_WRAPPER:-""}
out_dir=""
port=${VK_CHECK_PORT:-18081}
ubs=""
only="all"
fault_mode="none"
expect_spec=""
require_bitwise=0
expect_narrow_exact=0
expect_width_exact=0

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage 0 ;;
        --backend) backend=$2; shift 2 ;;
        --hip) backend="hip"; shift ;;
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

bin_dir=$(cd "$bin_dir" && pwd)

# Resolve backend (auto detects HIP from libggml-hip.so or a hip-1 tolerances file)
if [ "$backend" = "auto" ]; then
    if [ -n "$tolerances" ] && [ -f "$tolerances" ] && grep -q '"schema"[[:space:]]*:[[:space:]]*"hip-1"' "$tolerances"; then
        backend="hip"
    elif [ -f "$bin_dir/libggml-hip.so" ] && [ ! -f "$bin_dir/libggml-vulkan.so" ]; then
        backend="hip"
    else
        backend="vulkan"
    fi
fi
if [ "$backend" != "vulkan" ] && [ "$backend" != "hip" ]; then
    echo "ERROR: invalid --backend '$backend' (want auto, vulkan, or hip)" >&2
    exit 2
fi

if [ -z "$tools_dir" ]; then
    if [ "$backend" = "hip" ] && [ -x "$here/hip/bin/vk_mulmat_check" ]; then
        tools_dir="$here/hip/bin"
    else
        tools_dir="$here/bin"
    fi
fi

if [ -z "$tolerances" ]; then
    if [ "$backend" = "hip" ]; then
        tolerances="$here/hip/tolerances-hip.json"
    else
        tolerances="$here/tolerances.json"
    fi
fi

default_ubs="1,4,7,8,9,12,16,17"
if [ "$backend" = "hip" ]; then
    default_ubs="1,2,3,4,7,8,9,12,16,17"
fi
if [ -z "$ubs" ]; then
    ubs="$default_ubs"
fi

# Vulkan refuses non-empty env settings without --expect; HIP has no vk_mul_mat_total logger
if [ "$backend" = "vulkan" ] && [ -n "${env_settings// }" ] && [ -z "$expect_spec" ]; then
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

# Strip ALL inherited GGML_VK_* variables (and HIP/CUDA switch variables for HIP runs)
for v in $(env | awk -F= '/^GGML_VK_/ {print $1}'); do
    unset "$v"
done
if [ "$backend" = "hip" ]; then
    for v in $(env | awk -F= '/^(GGML_HIP_|GGML_CUDA_|HIP_LAUNCH_BLOCKING$|AMD_LOG_LEVEL$)/ {print $1}'); do
        unset "$v"
    done
fi

# Validate env_settings tokens strictly
env_arr=()
has_glimmer_on=0
has_glimmer_stats=0
if [ -n "${env_settings// }" ]; then
    for tok in $env_settings; do
        [[ "$tok" == *=* ]] || { echo "ERROR: invalid env token '$tok' (missing '=')" >&2; exit 2; }
        env_arr+=("$tok")
        [ "$tok" = "GGML_HIP_GLIMMER_Q4K=1" ] && has_glimmer_on=1
        [[ "$tok" == GGML_HIP_GLIMMER_Q4K_STATS=* ]] && has_glimmer_stats=1
    done
fi

# Backend-specific logging/runtime env
run_env_extra=()
lib_path="$bin_dir"
if [ "$backend" = "hip" ]; then
    if [ -d "$bin_dir/rocm/lib" ]; then
        lib_path="$bin_dir:$bin_dir/rocm/lib"
    fi
    if [ "$has_glimmer_on" = "1" ] && [ "$has_glimmer_stats" = "0" ]; then
        run_env_extra+=("GGML_HIP_GLIMMER_Q4K_STATS=1")
    fi
else
    run_env_extra+=("GGML_VK_LOG_MUL_MAT=1")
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
    all)
        if [ "$backend" = "hip" ] && [ -z "$mmproj" ]; then
            requested_stages="single_product,whole_model"
        else
            requested_stages="single_product,whole_model,server"
        fi
        ;;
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
    cmd=(env "LD_LIBRARY_PATH=$lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${run_env_extra[@]}" "${env_arr[@]}"
         "$tools_dir/vk_mulmat_check" --backend-dir "$bin_dir" --run-id "$run_id"
         --model-gguf "$model" --model-sha256 "$model_sha256" --drafter-gguf "$draft"
         --fault "$fault_mode" --out "$single_json")
    echo "[check.sh] running single-product checks (backend=$backend, run_id=$run_id, fault=$fault_mode)..." >&2
    run_gpu "${cmd[@]}" 2> "$single_log" || stage_rc=1
fi

if [ "$only" = "all" ] || [ "$only" = "whole" ]; then
    if [ "$backend" = "vulkan" ]; then
        [ -n "$model" ] && [ -n "$ref_logits" ] && [ -n "$stock_ub_dir" ] || {
            echo "ERROR: --model, --ref-logits, and --stock-ub-dir are required for whole-model check" >&2; exit 2;
        }
    else
        [ -n "$model" ] && [ -n "$ref_logits" ] || {
            echo "ERROR: --model and --ref-logits are required for HIP whole-model check" >&2; exit 2;
        }
    fi
    whole_json="$out_dir/whole_model.json"
    IFS=',' read -r -a ub_list <<< "$ubs"
    part_files=()
    batch_groups=()
    if [ "$backend" = "hip" ] && [ "$ubs" = "1,2,3,4,7,8,9,12,16,17" ]; then
        batch_groups=("1" "2,3,4" "7,8,17" "9,12,16")
    elif [ "$ubs" = "1,4,7,8,9,12,16,17" ]; then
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
        cmd=(env "LD_LIBRARY_PATH=$lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${run_env_extra[@]}" "${env_arr[@]}"
             "$tools_dir/vk_logits_check" --backend-dir "$bin_dir" --run-id "$run_id"
             --model "$model" --model-sha256 "$model_sha256"
             --ref "$ref_logits")
        [ -n "$stock_ub_dir" ] && cmd+=(--stock-ub-dir "$stock_ub_dir")
        cmd+=(--ubs "$grp" --fault "$grp_fault" --out "$part")
        echo "[check.sh] running whole-model logits (backend=$backend, ubs=$grp, fault=$grp_fault)..." >&2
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

if [[ ",$requested_stages," == *,server,* ]]; then
    [ -n "$model" ] && [ -n "$draft" ] && [ -n "$mmproj" ] || {
        echo "ERROR: --model, --draft, and --mmproj required for server check" >&2; exit 2;
    }
    server_json="$out_dir/server.json"
    srv_log_dir="$out_dir/server-logs"
    cmd=(env "LD_LIBRARY_PATH=$lib_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
         python3 "$here/scripts/server_check.py"
         --backend "$backend"
         --server "$bin_dir/llama-server"
         --model "$model" --draft "$draft" --mmproj "$mmproj"
         --port "$port" --run-id "$run_id"
         --prompt-date "$prompt_date" --tz "$tz"
         --baseline-env "$baseline_env" --candidate-env "$env_settings"
         --log-dir "$srv_log_dir" --out "$server_json")
    [ "$fault_mode" = "corrupt" ] && cmd+=(--corrupt)
    echo "[check.sh] running server checks (backend=$backend)..." >&2
    run_gpu "${cmd[@]}" || stage_rc=1
    for lf in "$srv_log_dir"/draft*_cand.log "$srv_log_dir"/server_multi.log "$srv_log_dir"/server_vision.log; do
        [ -f "$lf" ] && pipe_logs+=("server:$lf")
    done
fi

pipe_logs_csv=$(IFS=,; echo "${pipe_logs[*]}")
summary_json="$out_dir/summary.json"
eval_cmd=(python3 "$here/scripts/evaluate.py"
          --backend "$backend"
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
if [ "$only" != "all" ] || [ "$ubs" != "$default_ubs" ] || [ "$requested_stages" != "single_product,whole_model,server" ]; then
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
