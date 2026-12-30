#!/usr/bin/env bash
set -euo pipefail

# Wan2.2-TI2V-5B attribute edit training.
# The edit-video branch is sampled as 1:3 generated/original videos by the
# trainer; the manifest contains both source kinds.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
output_name="${1:-wan22-ti2v-5b-attribute-edit}"
model_base="${WAN22_MODEL_BASE:-${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}}"
if [[ "$(basename "${model_base}")" != "Wan2.2-TI2V-5B" ]]; then
  echo "Expected Wan2.2-TI2V-5B model directory, got: ${model_base}" >&2
  exit 1
fi
attribute_configs="${ATTRIBUTE_CONFIGS_PATTERN:-${repo_root}/attribute_control/multi-edit-benchmark-1208/*.yaml}"
output_root="${OUTPUT_ROOT:-${repo_root}/models/train_attribute_lora_multi-1216}"
run_root="${output_root}/${output_name}"
generated_root="${EDIT_VIDEO_GENERATED_ROOT:-${run_root}/generated_source_videos}"
mixed_root="${EDIT_VIDEO_ROOT:-${run_root}/mixed_source_videos}"

height="${HEIGHT:-704}"
width="${WIDTH:-1280}"
num_frames="${NUM_FRAMES:-37}"
nproc="${NPROC_PER_NODE:-8}"
gpus="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
master_port="${MASTER_PORT:-21431}"
gen_master_port="${EDIT_VIDEO_MASTER_PORT:-21432}"
python_bin="${PYTHON:-python}"
tokenizer_path="${TOKENIZER_PATH:-${model_base}/google/umt5-xxl}"
# Wan2.2-TI2V-5B uses the 48-channel high-compression Wan2.2 VAE.
# Do not silently fall back to Wan2.1_VAE (z_dim=16), which causes
# patch_embedding to receive 16 channels instead of the required 48.
vae_path="${VAE_PATH:-${model_base}/Wan2.2_VAE.pth}"
if [[ "$(basename "${vae_path}")" != "Wan2.2_VAE.pth" ]]; then
  echo "Invalid VAE for Wan2.2-TI2V-5B: ${vae_path}" >&2
  echo "Set VAE_PATH to the 48-channel Wan2.2_VAE.pth; Wan2.1_VAE.pth has z_dim=16." >&2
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
  [[ -s "${path}" ]] || { echo "Missing model file: ${path}" >&2; exit 1; }
done
vae_bytes="$(stat -c '%s' "${vae_path}")"
if (( vae_bytes < 1000000000 )); then
  echo "VAE is unexpectedly small (${vae_bytes} bytes): ${vae_path}" >&2
  echo "The Wan2.2 TI2V VAE is the high-compression 48-channel checkpoint, not Wan2.1_VAE." >&2
  exit 1
fi
echo "[model] Wan2.2 TI2V VAE: ${vae_path} (${vae_bytes} bytes)"
[[ -d "${tokenizer_path}" ]] || { echo "Missing tokenizer: ${tokenizer_path}" >&2; exit 1; }
compgen -G "${attribute_configs}" >/dev/null || {
  echo "No attribute YAML matched: ${attribute_configs}" >&2
  exit 1
}

model_paths_json="[
  [
    \"${model_base}/diffusion_pytorch_model-00001-of-00003.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00002-of-00003.safetensors\",
    \"${model_base}/diffusion_pytorch_model-00003-of-00003.safetensors\"
  ],
  \"${t5_path}\",
  \"${vae_path}\"
]"

export PYTHONPATH="${repo_root}:${PYTHONPATH:-}"

if [[ "${REUSE_MIXED_SOURCE:-0}" != "1" ]]; then
  env -u LD_LIBRARY_PATH -u LD_PRELOAD \
    CUDA_VISIBLE_DEVICES="${gpus}" \
    "${python_bin}" -m torch.distributed.run \
      --standalone --nproc_per_node="${nproc}" --master_port="${gen_master_port}" \
      "${repo_root}/training/core/prepare_source_videos.py" \
      --attribute_configs "${attribute_configs}" \
      --output_root "${generated_root}" \
      --fraction 0.5 \
      --height "${height}" --width "${width}" --num_frames "${num_frames}" \
      --num_inference_steps "${EDIT_VIDEO_STEPS:-50}" \
      --fps "${EDIT_VIDEO_FPS:-12}" \
      --quality "${EDIT_VIDEO_QUALITY:-5}" \
      --seed_base "${EDIT_VIDEO_SEED_BASE:-20261204}" \
      --cfg_scale "${EDIT_VIDEO_CFG_SCALE:-5.0}" \
      --sigma_shift "${EDIT_VIDEO_SIGMA_SHIFT:-5.0}" \
      --model_base "${model_base}" \
      --tokenizer_path "${tokenizer_path}" \
      --vae_path "${vae_path}" \
      --t5_path "${t5_path}" \
      ${EDIT_VIDEO_OVERWRITE:+--overwrite}
fi

"${python_bin}" "${repo_root}/training/core/prepare_edit_manifest.py" \
  --attribute_configs "${attribute_configs}" \
  --generated-root "${generated_root}" \
  --output-root "${mixed_root}" \
  ${MIXED_SOURCE_OVERWRITE:+--overwrite}

env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  CUDA_VISIBLE_DEVICES="${gpus}" \
  "${python_bin}" -m accelerate.commands.launch \
    --main_process_port "${master_port}" \
    --num_processes "${nproc}" --multi_gpu \
    "${repo_root}/training/core/train_gen_edit.py" \
    --attribute_configs "${attribute_configs}" \
    --dataset_base_path "${DATASET_BASE_PATH:-${repo_root}/data/example_video_dataset}" \
    --height "${height}" --width "${width}" --num_frames "${num_frames}" \
    --dataset_repeat "${DATASET_REPEAT:-1}" \
    --model_paths "${model_paths_json}" \
    --tokenizer_path "${tokenizer_path}" \
    --learning_rate "${LEARNING_RATE:-5e-5}" \
    --embedding_delta_lr "${EMBEDDING_DELTA_LR:-5e-5}" \
    --num_epochs "${NUM_EPOCHS:-500}" \
    --save_every_n_epochs "${SAVE_EVERY_N_EPOCHS:-25}" \
    --output_path "${run_root}" \
    --adapter_rank "${ADAPTER_RANK:-64}" \
    --scale_batch_size "${SCALE_BATCH_SIZE:-2}" \
    --scale_range "${SCALE_MIN:-0.0}" "${SCALE_MAX:-5.0}" \
    --neutral_fraction "${NEUTRAL_FRACTION:-0.2}" \
    --tau "${TAU:-1.0}" \
    --attribute_token_masking \
    --v9_attribute_pooling "${V9_ATTRIBUTE_POOLING:-0}" \
    --v9_branch_combination "${V9_BRANCH_COMBINATION:-additive}" \
    --distillation_loss_variant nccd \
    --distillation_alpha "${DISTILLATION_ALPHA:-1.0}" \
    --distillation_beta "${DISTILLATION_BETA:-1.0}" \
    --direction_kappa "${DIRECTION_KAPPA:-1.0}" \
    --neutral_consistency_weight 0.0 \
    --scale_geometry_weight 0.0 \
    --residual_norm_weight "${RESIDUAL_NORM_WEIGHT:-0.0}" \
    --generation_loss_weight "${GENERATION_LOSS_WEIGHT:-1.0}" \
    --edit_difference_loss_weight "${EDIT_DIFFERENCE_LOSS_WEIGHT:-0.5}" \
    --edit_zero_loss_weight "${EDIT_ZERO_LOSS_WEIGHT:-1.0}" \
    --edit_video_root "${mixed_root}" \
    --edit_video_fraction 0.75 \
    --edit_video_generated_fraction "${EDIT_VIDEO_GENERATED_FRACTION:-0.25}" \
    --edit_video_mix_mode "${EDIT_VIDEO_MIX_MODE:-balanced}" \
    --use_gradient_checkpointing_offload \
