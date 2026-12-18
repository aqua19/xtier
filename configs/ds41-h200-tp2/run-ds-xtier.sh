#!/usr/bin/env bash
# XTier on DeepSeek-V4.1-Flash-1214 (also compatible with 1017), TP=2 across two NVIDIA H200 141 GB
# (SM90 Hopper) GPUs sitting on separate NUMA nodes (0 and 1).
#
# Key SM90 / 2xH200 architectural choices (XTier v0.2.3 + SGLang main 22cc4c02cb):
#   1. SM90 has native Hopper FP8 Tensor Cores, FlashMLA, DeepGEMM and 227 KiB/block shared memory,
#      but NO hardware FP4 tensor cores: keep XTIER_PREFILL_FP4=0 and omit --enable-deepseek-v4-fp4-indexer;
#      use 128-wide prefill tiles with async MXFP4->BF16 unpack overlap.
#   2. L0..19 full GPU residency (XTIER_CACHE_FULL="0-19", 67.24 GiB/rank) + L20..39 adaptive/elastic
#      hot slots (140 base -> 192 elastic, 24.51 -> 33.62 GiB/rank):
#      - With --enable-decoder-swa-bounded-replay, non-final chunks of long prefills execute only L0..19,
#        eliminating PCIe H2D expert uploads on intermediate chunks (0 GB uploaded vs 72.2 GB/chunk).
#      - Decode mailbox round-trips are halved (20 layers instead of 40).
#      - Set LAYOUT=uniform for all-40-layer 256-slot baseline, or LAYOUT=native-early (XTIER_LAYERS=20-39)
#        to leave L0..19 on native SGLang Hopper MoE and save ~134.5 GiB host RAM.
#   3. One TP rank per NUMA node (XTIER_TP_NODES="0|1", --numa-node 0 1, SGLANG_NUMA_BIND_V2=0).
#   4. NVLink P2P enabled by default; set NO_NVLINK=1 on dual-socket PCIe boxes without NVLink bridge.
#
# Every knob below is overridable from the environment, e.g.:
#   M=/path/to/DeepSeek-V4.1-Flash-1214 DSPARK=1 DRYRUN=1 bash configs/ds41-h200-tp2/run-ds-xtier.sh
#   M=/path/to/DeepSeek-V4.1-Flash-1214 ENGRAM=nvme NO_NVLINK=1 bash configs/ds41-h200-tp2/run-ds-xtier.sh
set -eo pipefail

M=${M:?set M to the DeepSeek-V4.1-Flash-1214 checkpoint directory}
DRAFT_MODEL=${DRAFT_MODEL:-$M}
PY=${PY:-python3}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-18194}

# ---- CUDA / PyTorch / Hopper SM90 ----
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export FLASHINFER_DISABLE_VERSION_CHECK=${FLASHINFER_DISABLE_VERSION_CHECK:-1}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export FLASHINFER_CUDA_ARCH_LIST=${FLASHINFER_CUDA_ARCH_LIST:-9.0a}
export TVM_FFI_GPU_BACKEND=cuda
export TVM_FFI_CUDA_ARCH_LIST=${TVM_FFI_CUDA_ARCH_LIST:-9.0a}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-backend:native,expandable_segments:False}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-backend:native,expandable_segments:False}
export no_proxy=127.0.0.1,localhost,::1 NO_PROXY=127.0.0.1,localhost,::1
export MAX_JOBS=${MAX_JOBS:-4}
if [ -n "${RUSTUP_TOOLCHAIN_PIN:-}" ]; then export RUSTUP_TOOLCHAIN=$RUSTUP_TOOLCHAIN_PIN; fi

# ---- NUMA & SGLang native binding (strictly 1 GPU per NUMA node) ----
export SGLANG_DSV41_REASONING_EFFORT=${SGLANG_DSV41_REASONING_EFFORT:-max}
export SGLANG_NUMA_BIND_V2=${SGLANG_NUMA_BIND_V2:-0}
export SGLANG_AUTO_NUMA_BIND=${SGLANG_AUTO_NUMA_BIND:-0}
export SGLANG_CRASH_ON_NUMA_BIND_FAILURE=${SGLANG_CRASH_ON_NUMA_BIND_FAILURE:-1}

# ---- Layout presets: split-full (default) | uniform | native-early ----
LAYOUT=${LAYOUT:-split-full}
case "$LAYOUT" in
  split-full)
    # L0..19 full GPU resident (67.24 GiB/rank) + L20..39 140 base -> 192 elastic slots (24.51 -> 33.62 GiB/rank)
    export XTIER_LAYERS=${XTIER_LAYERS:-all}
    export XTIER_CACHE_FULL=${XTIER_CACHE_FULL:-0-19}
    export XTIER_CACHE_SLOTS=${XTIER_CACHE_SLOTS:-140}
    export XTIER_CACHE_ELASTIC_MAX_SLOTS=${XTIER_CACHE_ELASTIC_MAX_SLOTS:-192}
    ;;
  uniform)
    # All 40 layers uniform 256 base -> 288 elastic slots (89.65 -> 100.86 GiB/rank)
    export XTIER_LAYERS=${XTIER_LAYERS:-all}
    export XTIER_CACHE_FULL=${XTIER_CACHE_FULL:-""}
    export XTIER_CACHE_SLOTS=${XTIER_CACHE_SLOTS:-256}
    export XTIER_CACHE_ELASTIC_MAX_SLOTS=${XTIER_CACHE_ELASTIC_MAX_SLOTS:-288}
    ;;
  native-early)
    # L0..19 stay on native SGLang Hopper MoE (saves ~134.5 GiB host RAM); XTier manages L20..39 only
    export XTIER_LAYERS=${XTIER_LAYERS:-20-39}
    export XTIER_CACHE_FULL=${XTIER_CACHE_FULL:-""}
    export XTIER_CACHE_SLOTS=${XTIER_CACHE_SLOTS:-140}
    export XTIER_CACHE_ELASTIC_MAX_SLOTS=${XTIER_CACHE_ELASTIC_MAX_SLOTS:-192}
    ;;
  *)
    echo "Unsupported LAYOUT=$LAYOUT (expected split-full, uniform, or native-early)" >&2
    exit 2
    ;;
esac

# ---- XTier engine / cache / SM90 prefill ----
export XTIER=${XTIER:-1}
export XTIER_TP_NODES=${XTIER_TP_NODES:-"0|1"}
export XTIER_THREADS=${XTIER_THREADS:-48}
export XTIER_MAIN_CPUS=${XTIER_MAIN_CPUS:-auto}
export XTIER_THP=${XTIER_THP:-0}
export XTIER_SPIN_COUNT=${XTIER_SPIN_COUNT:-262144}
export XTIER_DYNAMIC=${XTIER_DYNAMIC:-2}
export XTIER_DOWN_BF16=${XTIER_DOWN_BF16:-1}
export XTIER_DOWN_GRAIN=${XTIER_DOWN_GRAIN:-24}
export XTIER_PRESTASH_K=${XTIER_PRESTASH_K:-8}
export XTIER_SLOT_TOKENS=${XTIER_SLOT_TOKENS:-24}

export XTIER_CACHE_PREFILL=${XTIER_CACHE_PREFILL:-staged}
export XTIER_CACHE_ADAPT=${XTIER_CACHE_ADAPT:-1}
export XTIER_CACHE_EVERY=${XTIER_CACHE_EVERY:-2}
export XTIER_CACHE_SWAPS=${XTIER_CACHE_SWAPS:-32}
export XTIER_CACHE_PROMPT=${XTIER_CACHE_PROMPT:-1}
export XTIER_CACHE_LOG=${XTIER_CACHE_LOG:-500}
export XTIER_CACHE_ELASTIC=${XTIER_CACHE_ELASTIC:-1}
export XTIER_CACHE_ELASTIC_BASE=${XTIER_CACHE_ELASTIC_BASE:-1.0}
export XTIER_CACHE_ELASTIC_RESERVE_GIB=${XTIER_CACHE_ELASTIC_RESERVE_GIB:-2.5}
export XTIER_CACHE_ELASTIC_CRITICAL_GIB=${XTIER_CACHE_ELASTIC_CRITICAL_GIB:-1.5}
if [ -n "${XTIER_CACHE_PROFILE:-}" ]; then export XTIER_CACHE_PROFILE; fi

# SM90 has no FP4 tensor cores: disable FP4 prefill and use 128-wide BF16/TF32 overlap pipeline
# (H200 has 227 KiB dynamic shared memory/block). Also disable L20/SM120 fp8_configs lookup by default.
export XTIER_FP8_CONFIGS=${XTIER_FP8_CONFIGS:-0}
export XTIER_DS_MHC_INPLACE=${XTIER_DS_MHC_INPLACE:-1}
export XTIER_PREFILL_CPU_SHARE=${XTIER_PREFILL_CPU_SHARE:-0}
export XTIER_PREFILL_FP4=0
export XTIER_PREFILL_UNPACK=1
export XTIER_PREFILL_PREFETCH=1
export XTIER_PREFILL_OVERLAP=${XTIER_PREFILL_OVERLAP:-1}
export XTIER_PREFILL_PREFETCH_CHUNKS=${XTIER_PREFILL_PREFETCH_CHUNKS:-6}
export XTIER_PREFILL_EXPERT_CHUNK=${XTIER_PREFILL_EXPERT_CHUNK:-8}
export XTIER_PREFILL_ROUTE_ACCUM=${XTIER_PREFILL_ROUTE_ACCUM:-1}
export XTIER_PREFILL_RELEASE_WORKSPACE=${XTIER_PREFILL_RELEASE_WORKSPACE:-1}
export XTIER_CPU_PREFILL_BATCH=${XTIER_CPU_PREFILL_BATCH:-2048}
export XTIER_GPU_PREFILL_MIN=${XTIER_GPU_PREFILL_MIN:-256}
export XTIER_HYBRID_PREFILL_MAX=${XTIER_HYBRID_PREFILL_MAX:-256}
export XTIER_SPLIT_PREFILL_MAX=${XTIER_SPLIT_PREFILL_MAX:-4096}
export XTIER_DOWN_PRECISION=${XTIER_DOWN_PRECISION:-tf32}
export XTIER_PREFILL_TILE_M=${XTIER_PREFILL_TILE_M:-64}
export XTIER_GATE_BN=${XTIER_GATE_BN:-128}
export XTIER_GATE_LAUNCH=${XTIER_GATE_LAUNCH:-"8,3"}
export XTIER_DOWN_BN=${XTIER_DOWN_BN:-128}
export XTIER_DOWN_BK=${XTIER_DOWN_BK:-64}
export XTIER_DOWN_LAUNCH=${XTIER_DOWN_LAUNCH:-"8,3"}

# ---- Engram placement: RAM (>=640 GiB host or native-early >=512 GiB) or NVMe row store ----
ENGRAM=${ENGRAM:-ram}
ENGRAM_ARGS=()
if [ "$ENGRAM" = nvme ]; then
  export XTIER_ENGRAM_ROWS=nvme
  export XTIER_ENGRAM_MODEL="$M"
  export XTIER_ENGRAM_CACHE_GIB=${XTIER_ENGRAM_CACHE_GIB:-8}
elif [ "$ENGRAM" = ram ]; then
  export XTIER_ENGRAM_ROWS=""
  ENGRAM_ARGS=(--engram-config '{"placement":"cpu"}')
else
  echo "Unsupported ENGRAM=$ENGRAM (expected ram or nvme)" >&2
  exit 2
fi

# ---- Context / shared KV pool & 1M RoPE extension ----
CONTEXT=${CONTEXT:-1048576}
KV_POOL=${KV_POOL:-2097152}
if (( KV_POOL < CONTEXT )); then KV_POOL=$CONTEXT; fi
CTX_ARGS=()
if (( CONTEXT >= 1048576 )); then
  SEQ_LEN=$((CONTEXT + 2))
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
  CTX_ARGS=(--json-model-override-args "{\"max_position_embeddings\":$((CONTEXT + 512))}")
else
  SEQ_LEN=$CONTEXT
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=0
fi
TOKEN_POOL=$((KV_POOL >= 1048576 ? KV_POOL + 512 : KV_POOL))

# ---- DSpark speculative decoding + SGLang 22cc4c02cb fast-path flags ----
SPEC=()
if [ "${DSPARK:-1}" = 1 ]; then
  export XTIER_DRAFT=${XTIER_DRAFT:-1}
  export XTIER_DRAFT_SLOTS=${XTIER_DRAFT_SLOTS:--1}
  export XTIER_DSPARK_TRUNCATE=${XTIER_DSPARK_TRUNCATE:-0.25}
  export XTIER_RECALL=${XTIER_RECALL:-1}
  export SGLANG_RAGGED_VERIFY_MODE=${SGLANG_RAGGED_VERIFY_MODE:-compact}
  export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=${SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE:-1}
  export SGLANG_OPT_DSV41_DSPARK_MID_FOLD=${SGLANG_OPT_DSV41_DSPARK_MID_FOLD:-1}
  export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=${SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS:-1}
  export SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW=${SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW:-1}
  export SGLANG_OPT_FREEZE_ENV_READS=${SGLANG_OPT_FREEZE_ENV_READS:-1}
  export SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=${SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED:-1}
  export SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING=${SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING:-1}
  SPEC=(
    --speculative-draft-model-path "$DRAFT_MODEL"
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 5
    --speculative-num-draft-tokens 6
  )
  # Pass SPS_TABLE only when calibrated on this H200 host via tools/sps_profile.py.
  # Since v0.2.1 padded compact rows skip all 40 MoE layers via active_flags; do NOT pass
  # --speculative-dspark-align-verify-tokens-to-graph-tier.
  if [ -n "${SPS_TABLE:-}" ]; then
    SPEC+=(--speculative-dspark-sps-table-path "$SPS_TABLE")
  fi
fi

# ---- Interconnect: NVLink P2P by default; set NO_NVLINK=1 on cross-socket PCIe boxes ----
INTERCONNECT_ARGS=()
if [ "${NO_NVLINK:-0}" = 1 ]; then
  export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}
  INTERCONNECT_ARGS=(--disable-custom-all-reduce)
fi

# ---- Prefill-decode interleave ----
PDI=${PDI:-16}
PDI_ARGS=()
if [ "$PDI" != 0 ]; then
  PDI_ARGS=(--prefill-decode-interval "$PDI" --prefill-decode-interval-min-bs 0)
fi

# ---- Server ----
CHUNK=${CHUNK:-32768}
PREFILL_TOKENS=${PREFILL_TOKENS:-$CHUNK}
ARGS=(
  --model-path "$M"
  --served-model-name "${XTIER_SERVED_MODEL:-DeepSeek-V4.1-Flash}"
  --host "$HOST" --port "$PORT"
  --tp-size 2
  --numa-node "${NUMA_NODE_0:-0}" "${NUMA_NODE_1:-1}"
  --trust-remote-code
  --skip-server-warmup
  --max-running-requests "${MAX_REQ:-8}"
  --cuda-graph-max-bs-decode "${GRAPH_BS:-8}"
  --schedule-policy "${SCHEDULE:-fcfs}"
  --context-length "$SEQ_LEN"
  --max-total-tokens "$TOKEN_POOL"
  --chunked-prefill-size "$CHUNK"
  --max-prefill-tokens "$PREFILL_TOKENS"
  --mem-fraction-static "${MEM:-0.86}"
  --disable-shared-experts-fusion
  --cuda-graph-backend-prefill disabled
  --cuda-graph-backend-decode full
  --fp8-gemm-backend "${FP8_GEMM:-deep_gemm}"
  --enable-decoder-swa-bounded-replay
  --reasoning-parser deepseek-v41
  --tool-call-parser deepseekv41
  --watchdog-timeout 1200
  --enable-metrics
  --enable-cache-report
  --weight-loader-drop-cache-after-load
)
if [ "${#INTERCONNECT_ARGS[@]}" -gt 0 ]; then ARGS+=("${INTERCONNECT_ARGS[@]}"); fi
if [ "${#PDI_ARGS[@]}" -gt 0 ]; then ARGS+=("${PDI_ARGS[@]}"); fi
if [ "${#ENGRAM_ARGS[@]}" -gt 0 ]; then ARGS+=("${ENGRAM_ARGS[@]}"); fi
if [ "${#CTX_ARGS[@]}" -gt 0 ]; then ARGS+=("${CTX_ARGS[@]}"); fi
if [ "${#SPEC[@]}" -gt 0 ]; then ARGS+=("${SPEC[@]}"); fi

if [ "${DRYRUN:-0}" = 1 ]; then
  printf '%s\n' "${ARGS[@]}"
  exit 0
fi

exec "$PY" -m sglang.launch_server "${ARGS[@]}" "$@"
