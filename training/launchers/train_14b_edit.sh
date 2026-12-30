#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
model_base="${WAN14B_MODEL_BASE:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-14B}"
output_name="${1:-wan21-t2v-14b-attribute-edit}"
attribute_configs="${ATTRIBUTE_CONFIGS_PATTERN:-${repo_root}/attribute_control/train-attribute/*.yaml}"
tokenizer_path="${TOKENIZER_PATH:-${model_base}/google/umt5-xxl}"
edit_video_root="${EDIT_VIDEO_ROOT:-${repo_root}/models/train_attribute_lora_multi-1216/${output_name}/edit_source_videos}"

model_paths_json="[
  [
    \"${model_base}/diffusion_pytorch_model-00001-of-00006.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00002-of-00006.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00003-of-00006.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00004-of-00006.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00005-of-00006.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00006-of-00006.safetensors\"
  ],
  \"${model_base}/models_t5_umt5-xxl-enc-bf16.pth\",
  \"${model_base}/Wan2.1_VAE.pth\"
]"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MASTER_PORT="${MASTER_PORT:-21463}"
export ATTRIBUTE_CONFIGS_PATTERN="${attribute_configs}"
export DIFFSYNTH_MODEL_BASE_PATH="${model_base}"
export MODEL_PATHS_JSON="${model_paths_json}"
export TOKENIZER_PATH="${tokenizer_path}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${repo_root}/models/train_attribute_lora_multi-1216}"

export HEIGHT="${HEIGHT:-480}"
export WIDTH="${WIDTH:-832}"
export NUM_FRAMES="${NUM_FRAMES:-37}"
export LEARNING_RATE="${LEARNING_RATE:-5e-5}"
export EMBEDDING_DELTA_LR="${EMBEDDING_DELTA_LR:-5e-5}"
export NUM_EPOCHS="${NUM_EPOCHS:-500}"
export SAVE_EVERY_N_EPOCHS="${SAVE_EVERY_N_EPOCHS:-25}"
export ADAPTER_RANK="${ADAPTER_RANK:-64}"
export SCALE_BATCH_SIZE="${SCALE_BATCH_SIZE:-2}"
export SCALE_MIN="${SCALE_MIN:-0.0}"
export SCALE_MAX="${SCALE_MAX:-5.0}"
export NEUTRAL_FRACTION="${NEUTRAL_FRACTION:-0.2}"
export TAU="${TAU:-1.0}"
export DISTILLATION_ALPHA="${DISTILLATION_ALPHA:-1.0}"
export DISTILLATION_BETA="${DISTILLATION_BETA:-1.0}"
export GENERATION_LOSS_WEIGHT="${GENERATION_LOSS_WEIGHT:-1.0}"
export EDIT_DIFFERENCE_LOSS_WEIGHT="${EDIT_DIFFERENCE_LOSS_WEIGHT:-0.5}"
export EDIT_ZERO_LOSS_WEIGHT="${EDIT_ZERO_LOSS_WEIGHT:-1.0}"
export EDIT_VIDEO_FRACTION="${EDIT_VIDEO_FRACTION:-0.75}"
export EDIT_VIDEO_GENERATED_FRACTION="${EDIT_VIDEO_GENERATED_FRACTION:-0.25}"
export EDIT_VIDEO_MIX_MODE="${EDIT_VIDEO_MIX_MODE:-balanced_available}"
export EDIT_VIDEO_ROOT="${edit_video_root}"
export REUSE_EDIT_VIDEO_ROOT="${REUSE_EDIT_VIDEO_ROOT:-0}"
export USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"

exec env -u LD_LIBRARY_PATH -u LD_PRELOAD bash "${repo_root}/training/launchers/train_attributes.sh" "${output_name}"
