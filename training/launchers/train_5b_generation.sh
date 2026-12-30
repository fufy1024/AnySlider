#!/usr/bin/env bash
set -euo pipefail

# Wan2.2-TI2V-5B attribute generation.
# The optional first positional argument overrides the descriptive output name.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
model_base="${WAN22_MODEL_BASE:-${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}}"
output_name="${1:-wan22-ti2v-5b-attribute-generation}"
tokenizer_path="${TOKENIZER_PATH:-${model_base}/google/umt5-xxl}"
vae_path="${VAE_PATH:-${model_base}/Wan2.2_VAE.pth}"
if [[ "$(basename "${vae_path}")" != "Wan2.2_VAE.pth" ]]; then
  echo "5B generation requires the 48-channel Wan2.2_VAE.pth: ${vae_path}" >&2
  exit 1
fi
if [[ -n "${T5_PATH:-}" ]]; then
  t5_path="${T5_PATH}"
elif [[ -s "${model_base}/models_t5_umt5-xxl-enc-bf16.pth.3" ]]; then
  t5_path="${model_base}/models_t5_umt5-xxl-enc-bf16.pth.3"
else
  t5_path="${model_base}/models_t5_umt5-xxl-enc-bf16.pth"
fi

required_files=(
  "${model_base}/diffusion_pytorch_model-00001-of-00003.safetensors"
  "${model_base}/diffusion_pytorch_model-00002-of-00003.safetensors"
  "${model_base}/diffusion_pytorch_model-00003-of-00003.safetensors"
  "${t5_path}"
  "${vae_path}"
)
for path in "${required_files[@]}"; do
  if [[ ! -s "${path}" ]]; then
    echo "Missing or empty Wan2.2-TI2V-5B model file: ${path}" >&2
    exit 1
  fi
done
vae_bytes="$(stat -c '%s' "${vae_path}")"
if (( vae_bytes < 1000000000 )); then
  echo "Wan2.2 VAE is unexpectedly small (${vae_bytes} bytes): ${vae_path}" >&2
  exit 1
fi
if [[ ! -d "${tokenizer_path}" ]]; then
  echo "Missing Wan tokenizer directory: ${tokenizer_path}" >&2
  exit 1
fi

attribute_configs="${ATTRIBUTE_CONFIGS_PATTERN:-${repo_root}/attribute_control/multi-tokendial-1201/*.yaml}"
if ! compgen -G "${attribute_configs}" >/dev/null; then
  echo "No attribute YAML matched: ${attribute_configs}" >&2
  exit 1
fi

model_paths_json="[
  [
    \"${model_base}/diffusion_pytorch_model-00001-of-00003.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00002-of-00003.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00003-of-00003.safetensors\"
  ],
  \"${t5_path}\",
  \"${vae_path}\"
]"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MASTER_PORT="${MASTER_PORT:-21430}"
export ATTRIBUTE_CONFIGS_PATTERN="${attribute_configs}"
export DATASET_REPEAT="${DATASET_REPEAT:-1}"
export NUM_EPOCHS="${NUM_EPOCHS:-300}"
export SAVE_EVERY_N_EPOCHS="${SAVE_EVERY_N_EPOCHS:-20}"
export HEIGHT="${HEIGHT:-704}"
export WIDTH="${WIDTH:-1280}"
export NUM_FRAMES="${NUM_FRAMES:-37}"
export LEARNING_RATE="${LEARNING_RATE:-5e-5}"
export EMBEDDING_DELTA_LR="${EMBEDDING_DELTA_LR:-5e-5}"
export ADAPTER_RANK="${ADAPTER_RANK:-64}"
export SCALE_BATCH_SIZE="${SCALE_BATCH_SIZE:-2}"
export SCALE_MIN="${SCALE_MIN:-0.0}"
export SCALE_MAX="${SCALE_MAX:-5.0}"
export NEUTRAL_FRACTION="${NEUTRAL_FRACTION:-0.2}"
export TAU="${TAU:-1.0}"
export DIRECTION_KAPPA="${DIRECTION_KAPPA:-1.0}"
export V9_ATTRIBUTE_POOLING="${V9_ATTRIBUTE_POOLING:-0}"
export V9_BRANCH_COMBINATION="${V9_BRANCH_COMBINATION:-additive}"
export DISTILLATION_ALPHA="${DISTILLATION_ALPHA:-1.0}"
export DISTILLATION_BETA="${DISTILLATION_BETA:-1.0}"
export RESIDUAL_NORM_WEIGHT="${RESIDUAL_NORM_WEIGHT:-0.0}"
export GENERATION_LOSS_WEIGHT="${GENERATION_LOSS_WEIGHT:-1.0}"
export EDIT_DIFFERENCE_LOSS_WEIGHT="${EDIT_DIFFERENCE_LOSS_WEIGHT:-0.0}"
export EDIT_ZERO_LOSS_WEIGHT="${EDIT_ZERO_LOSS_WEIGHT:-1.0}"
export EDIT_VIDEO_FRACTION="${EDIT_VIDEO_FRACTION:-0.0}"
export USE_GRADIENT_CHECKPOINTING_OFFLOAD="${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-1}"
export DIFFSYNTH_MODEL_BASE_PATH="${model_base}"
export MODEL_PATHS_JSON="${model_paths_json}"
export TOKENIZER_PATH="${tokenizer_path}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${repo_root}/models/train_attribute_lora_multi-gen-1216}"

exec env -u LD_LIBRARY_PATH -u LD_PRELOAD bash "${repo_root}/training/launchers/train_attributes.sh" \
  "${output_name}"
