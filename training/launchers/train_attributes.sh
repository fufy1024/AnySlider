#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
  echo "usage: train_attributes.sh OUTPUT_NAME" >&2
  exit 2
fi
variant="${VARIANT:-v10-2}"
output_name="$1"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
export MASTER_PORT="${MASTER_PORT:-21420}"

nproc_per_node="${NPROC_PER_NODE:-1}"
if ! [[ "${nproc_per_node}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer, got ${nproc_per_node}" >&2
  exit 2
fi
launch_args=(--main_process_port "${MASTER_PORT}" --num_processes "${nproc_per_node}")
if (( nproc_per_node > 1 )); then
  launch_args+=(--multi_gpu)
fi

attribute_configs="${ATTRIBUTE_CONFIGS_PATTERN:-${repo_root}/attribute_control/train-attribute/*.yaml}"
height="${HEIGHT:-480}"
width="${WIDTH:-832}"
num_frames="${NUM_FRAMES:-41}"
edit_video_fraction="${EDIT_VIDEO_FRACTION:-0.0}"
python_bin="${PYTHON:-python}"
model_base="${DIFFSYNTH_MODEL_BASE_PATH:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B}"
output_root="${OUTPUT_ROOT:-${repo_root}/models/train_attribute_lora_multi}"
tokenizer_path="${TOKENIZER_PATH:-}"
if [[ -n "${MODEL_PATHS_JSON:-}" ]]; then
  model_paths_json="${MODEL_PATHS_JSON}"
else
  model_paths_json="[
    \"${model_base}/diffusion_pytorch_model.safetensors\",
    \"${model_base}/models_t5_umt5-xxl-enc-bf16.pth\",
    \"${model_base}/Wan2.1_VAE.pth\"
  ]"
fi

fraction_enabled="$(
  "${python_bin}" -c '
import sys
value = float(sys.argv[1])
if not 0.0 <= value < 1.0:
    raise SystemExit("EDIT_VIDEO_FRACTION must be in [0, 1)")
print(int(value > 0.0))
' "${edit_video_fraction}"
)"

optional_args=()
if [[ "${fraction_enabled}" == "1" ]]; then
  edit_video_root="${EDIT_VIDEO_ROOT:-${output_root}/${output_name}/edit_source_videos}"
  if [[ "${REUSE_EDIT_VIDEO_ROOT:-0}" == "1" ]]; then
    if [[ ! -s "${edit_video_root}/manifest.jsonl" ]]; then
      echo "REUSE_EDIT_VIDEO_ROOT=1 but manifest is missing: ${edit_video_root}/manifest.jsonl" >&2
      exit 1
    fi
    echo "Reusing existing edit-video manifest: ${edit_video_root}/manifest.jsonl"
  else
    generator_args=(
      --attribute_configs "${attribute_configs}"
      --output_root "${edit_video_root}"
      --fraction "${edit_video_fraction}"
      --height "${height}"
      --width "${width}"
      --num_frames "${num_frames}"
      --num_inference_steps "${EDIT_VIDEO_STEPS:-50}"
      --fps "${EDIT_VIDEO_FPS:-12}"
      --quality "${EDIT_VIDEO_QUALITY:-5}"
      --seed_base "${EDIT_VIDEO_SEED_BASE:-20261204}"
      --cfg_scale "${EDIT_VIDEO_CFG_SCALE:-5.0}"
      --sigma_shift "${EDIT_VIDEO_SIGMA_SHIFT:-5.0}"
      --model_base "${model_base}"
    )
    if [[ -n "${tokenizer_path}" ]]; then
      generator_args+=(--tokenizer_path "${tokenizer_path}")
    fi
    if [[ "${EDIT_VIDEO_OVERWRITE:-0}" == "1" ]]; then
      generator_args+=(--overwrite)
    fi
    if [[ -n "${EDIT_VIDEO_NEGATIVE_PROMPT:-}" ]]; then
      generator_args+=(--negative_prompt "${EDIT_VIDEO_NEGATIVE_PROMPT}")
    fi

    echo "Preparing balanced Wan source videos before training:"
    echo "  fraction=${edit_video_fraction}"
    echo "  output_root=${edit_video_root}"
    generator_launch=(
      "${python_bin}" -m torch.distributed.run
      --standalone
      --nproc_per_node="${nproc_per_node}"
      --master_port="${EDIT_VIDEO_MASTER_PORT:-21419}"
      training/core/prepare_source_videos.py
    )
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${generator_launch[@]}" "${generator_args[@]}"
  fi

  optional_args+=(--edit_video_root "${edit_video_root}")
else
  echo "EDIT_VIDEO_FRACTION=0: skip Wan source-video generation"
fi

if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  optional_args+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [[ -n "${INITIAL_EPOCH:-}" ]]; then
  optional_args+=(--initial_epoch "${INITIAL_EPOCH}")
fi
if [[ -n "${tokenizer_path}" ]]; then
  optional_args+=(--tokenizer_path "${tokenizer_path}")
fi
if [[ "${USE_GRADIENT_CHECKPOINTING_OFFLOAD:-0}" == "1" ]]; then
  optional_args+=(--use_gradient_checkpointing_offload)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "Dry run: configuration validated; training was not started."
  echo "  model_base=${model_base}"
  echo "  output_path=${output_root}/${output_name}"
  echo "  resolution=${height}x${width}, frames=${num_frames}"
  exit 0
fi

accelerate launch "${launch_args[@]}" \
  training/core/train_gen_edit.py \
  --variant "${variant}" \
  --attribute_configs "${attribute_configs}" \
  --dataset_base_path "${DATASET_BASE_PATH:-${repo_root}/attribute_control/train-attribute}" \
  --height "${height}" \
  --width "${width}" \
  --num_frames "${num_frames}" \
  --dataset_repeat "${DATASET_REPEAT:-1}" \
  --model_paths "${model_paths_json}" \
  --learning_rate "${LEARNING_RATE:-1e-4}" \
  --embedding_delta_lr "${EMBEDDING_DELTA_LR:-1e-4}" \
  --num_epochs "${NUM_EPOCHS:-500}" \
  --save_every_n_epochs "${SAVE_EVERY_N_EPOCHS:-20}" \
  --output_path "${output_root}/${output_name}" \
  --adapter_rank "${ADAPTER_RANK:-64}" \
  --scale_batch_size "${SCALE_BATCH_SIZE:-4}" \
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
  --edit_video_fraction "${edit_video_fraction}" \
  --edit_video_generated_fraction "${EDIT_VIDEO_GENERATED_FRACTION:-0.5}" \
  --edit_video_mix_mode "${EDIT_VIDEO_MIX_MODE:-all}" \
  "${optional_args[@]}"
