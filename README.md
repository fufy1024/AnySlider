# AnySlider

AnySlider is a unified framework for continuous attribute control in video generation and video editing. Given a natural-language attribute and a signed scalar strength, it progressively increases or decreases appearance and motion attributes while preserving non-target content and temporal structure. A shared controller learns responses for many attributes, so users do not need a separately trained slider for every attribute.

This repository contains the Wan-based research implementation described in [AnySlider: Unified Continuous Attribute Control for Video Generation and Editing](main.pdf). It provides training launchers, text-to-video attribute generation, FlowEdit-style video-to-video editing, and evaluation utilities.

## Method overview

The paper introduces three complementary components:

- **Cross-Space Semantic Direction Distillation (CSDD)** distills positive-versus-negative velocity differences from the frozen generator into the text-conditioning space.
- **Parity-Decoupled Attribute Modulation (PDAM)** anchors modulation at a shared neutral reference and separates odd directional responses from even, magnitude-dependent corrections.
- **Individual–Compositional Attribute Supervision (ICAS)** jointly supervises neutral, individual-attribute, and multi-attribute responses.

![AnySlider framework](assets/framework-1224.jpg)

Positive and negative scalar values move the same attribute in opposite directions. Multiple attributes can be controlled jointly through the shared controller.

![Qualitative and quantitative results](assets/fig2.jpg)

## Repository layout

~~~text
training/launchers/       Training entry points for Wan2.1 and Wan2.2
training/core/            Training and source-video preparation code
inference/generate.py     Distributed attribute generation
inference/edit.py        Distributed benchmark editing
evaluation/               Generation and edit evaluators
evaluation/resources/     Evaluation resources
attribute_control/        Attribute definitions and training manifests
configs/cases/            Generation case manifests
assets/                   README figures
main.pdf                 Paper
~~~

Base models, trained checkpoints, generated videos, and the full edit benchmark are kept outside version control.

## Installation

Recommended environment: Linux, Python 3.10, CUDA, and a recent NVIDIA driver. The multi-GPU launchers default to eight GPUs. The following uses PyTorch 2.6.0 with CUDA 12.4 as a reference; install the PyTorch build matching your driver if needed.

~~~bash
conda create -n anyslider python=3.10 -y
conda activate anyslider
python -m pip install --upgrade pip
python -m pip install --force-reinstall \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .

# Required only for evaluation
python -m pip install -r evaluation/requirements.txt
~~~

Run commands from the repository root. The following setup keeps all downloaded weights under `.models/`; change `MODEL_ROOT` or any individual path if you already have a local model cache.

### Common paths

```bash
export ANYSLIDER_ROOT="${ANYSLIDER_ROOT:-$(pwd)}"
export PYTHONPATH="$ANYSLIDER_ROOT:${PYTHONPATH:-}"
export MODEL_ROOT="${MODEL_ROOT:-$ANYSLIDER_ROOT/.models}"

export WAN13B_MODEL_BASE="${WAN13B_MODEL_BASE:-$MODEL_ROOT/Wan2.1-T2V-1.3B}"
export WAN22_MODEL_BASE="${WAN22_MODEL_BASE:-$MODEL_ROOT/Wan2.2-TI2V-5B}"
export WAN14B_MODEL_BASE="${WAN14B_MODEL_BASE:-$MODEL_ROOT/Wan2.1-T2V-14B}"
export ANYSLIDER_BENCH_ROOT="${ANYSLIDER_BENCH_ROOT:-$ANYSLIDER_ROOT/AnySlider-Bench}"

export CLIP_MODEL="${CLIP_MODEL:-$MODEL_ROOT/clip-vit-base-patch32}"
export PICKSCORE_MODEL="${PICKSCORE_MODEL:-$MODEL_ROOT/PickScore_v1}"
export PICKSCORE_PROCESSOR="${PICKSCORE_PROCESSOR:-$MODEL_ROOT/CLIP-ViT-H-14-laion2B-s32B-b79K}"
export VICLIP_CHECKPOINT="${VICLIP_CHECKPOINT:-$MODEL_ROOT/ViCLIP/ViClip-InternVid-10M-FLT.pth}"
export TORCH_HOME="${TORCH_HOME:-$MODEL_ROOT/torch-cache}"

export ATTRIBUTE_CONFIGS_PATTERN="$ANYSLIDER_ROOT/attribute_control/train-attribute/*.yaml"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
```

### Model and data dependencies

Install the Hugging Face CLI once:

```bash
python -m pip install -U "huggingface_hub[cli]"
```

Download only the Wan model used by your experiment. These base checkpoints are required for training and inference:

```bash
# Wan2.1-T2V-1.3B
export WAN13B_MODEL_BASE="$MODEL_ROOT/Wan2.1-T2V-1.3B"
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir "$WAN13B_MODEL_BASE"

# Wan2.2-TI2V-5B
export WAN22_MODEL_BASE="$MODEL_ROOT/Wan2.2-TI2V-5B"
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir "$WAN22_MODEL_BASE"

# Wan2.1-T2V-14B
export WAN14B_MODEL_BASE="$MODEL_ROOT/Wan2.1-T2V-14B"
hf download Wan-AI/Wan2.1-T2V-14B \
  --local-dir "$WAN14B_MODEL_BASE"
```

Wan2.2-TI2V-5B must use `Wan2.2_VAE.pth`; Wan2.1 models must use `Wan2.1_VAE.pth`. Set the T5 encoder explicitly after downloading Wan2.2:

```bash
export WAN22_T5_PATH="$WAN22_MODEL_BASE/models_t5_umt5-xxl-enc-bf16.pth"
# If your snapshot contains the split encoder instead, use:
# export WAN22_T5_PATH="$WAN22_MODEL_BASE/models_t5_umt5-xxl-enc-bf16.pth.3"
```

The tokenizer is included in each Wan directory under `google/umt5-xxl/`.

Training produces an AnySlider controller checkpoint such as:

```text
models/<run-name>/<checkpoint-file>.safetensors
```

This is not a complete video model. Inference still needs the matching Wan DiT, T5 encoder/tokenizer, and VAE above.

Download the following scoring weights only when running evaluation:

```bash
# CLIP metric
export CLIP_MODEL="$MODEL_ROOT/clip-vit-base-patch32"
hf download openai/clip-vit-base-patch32 \
  --local-dir "$CLIP_MODEL"

# PickScore
export PICKSCORE_MODEL="$MODEL_ROOT/PickScore_v1"
hf download yuvalkirstain/PickScore_v1 \
  --local-dir "$PICKSCORE_MODEL"

# PickScore processor
export PICKSCORE_PROCESSOR="$MODEL_ROOT/CLIP-ViT-H-14-laion2B-s32B-b79K"
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --local-dir "$PICKSCORE_PROCESSOR"

# ViCLIP
export VICLIP_CHECKPOINT="$MODEL_ROOT/ViCLIP/ViClip-InternVid-10M-FLT.pth"
mkdir -p "$(dirname "$VICLIP_CHECKPOINT")"
hf download OpenGVLab/VBench_Used_Models ViClip-InternVid-10M-FLT.pth \
  --local-dir "$(dirname "$VICLIP_CHECKPOINT")"
```

ViCLIP also needs the BPE vocabulary provided by `evaluation/requirements.txt`. Add `--skip-viclip` when ViCLIP is unavailable.

LPIPS uses an AlexNet checkpoint downloaded by torchvision, not Hugging Face. For offline evaluation:

```bash
mkdir -p "$TORCH_HOME/hub/checkpoints"
curl -L https://download.pytorch.org/models/alexnet-owt-7be5be79.pth \
  -o "$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth"
```

### AnySlider-Bench

AnySlider-Bench is a separate real-video editing benchmark hosted as the
[ffy2000/AnySlider-bench](https://huggingface.co/datasets/ffy2000/AnySlider-bench)
Hugging Face Dataset. Download it outside Git version control and place it at
`$ANYSLIDER_BENCH_ROOT` (default: `$ANYSLIDER_ROOT/AnySlider-Bench`):

```bash
export ANYSLIDER_BENCH_ROOT="${ANYSLIDER_BENCH_ROOT:-$ANYSLIDER_ROOT/AnySlider-Bench}"
hf download ffy2000/AnySlider-bench \
  --repo-type dataset \
  --local-dir "$ANYSLIDER_BENCH_ROOT"
```

You can verify the downloaded layout with:

```bash
test -f "$ANYSLIDER_BENCH_ROOT/multi_edit_benchmark_200_v2v_cases.yaml"
test -d "$ANYSLIDER_BENCH_ROOT/tv2v-priority-originals"
```

It should contain:

~~~text
AnySlider-Bench/
├── multi_edit_benchmark_200_v2v_cases.yaml
├── instructions.md
├── instructions/
└── tv2v-priority-originals/
~~~

It contains 200 cases from 40 source videos, covering 8 concepts and 40 attributes. The benchmark source videos are needed only for training/evaluation paths that use original edit clips, or for inference with `--source_mode benchmark`. If you store the dataset elsewhere, set `ANYSLIDER_BENCH_ROOT` to that directory or pass it explicitly with `--benchmark_root /path/to/AnySlider-Bench`.

## Training

Both generation-only and joint generation/edit training use the unified `attribute_control/train-attribute/*.yaml` dataset.

### Generation training (Wan2.2-TI2V-5B)

~~~bash
cd "$ANYSLIDER_ROOT"
export ATTRIBUTE_CONFIGS_PATTERN="$ANYSLIDER_ROOT/attribute_control/train-attribute/*.yaml"
export GENERATION_TRAIN_OUTPUT_ROOT="${GENERATION_TRAIN_OUTPUT_ROOT:-${OUTPUT_ROOT:-$ANYSLIDER_ROOT/models/train_attribute_lora_multi-gen-1216}}"
export GENERATION_TRAIN_RUN_NAME="${GENERATION_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute-generation}"
export OUTPUT_ROOT="$GENERATION_TRAIN_OUTPUT_ROOT"

bash training/launchers/train_5b_generation.sh \
  "$GENERATION_TRAIN_RUN_NAME"
~~~

### Joint generation/edit training (Wan2.2-TI2V-5B)

~~~bash
cd "$ANYSLIDER_ROOT"
export ATTRIBUTE_CONFIGS_PATTERN="$ANYSLIDER_ROOT/attribute_control/train-attribute/*.yaml"
export EDIT_TRAIN_OUTPUT_ROOT="${EDIT_TRAIN_OUTPUT_ROOT:-${OUTPUT_ROOT:-$ANYSLIDER_ROOT/models/train_attribute_lora_multi-1216}}"
export EDIT_TRAIN_RUN_NAME="${EDIT_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute}"
export OUTPUT_ROOT="$EDIT_TRAIN_OUTPUT_ROOT"

bash training/launchers/train_5b_edit_benchmark.sh \
  "$EDIT_TRAIN_RUN_NAME"
~~~

The edit launcher prepares neutral Wan source videos and mixes generated and real source videos before training. Set REUSE_MIXED_SOURCE=1 to reuse a prepared cache.

Other generation launchers:

~~~bash
# Wan2.1-T2V-1.3B, 832x480
WAN13B_MODEL_BASE="$WAN13B_MODEL_BASE" \
bash training/launchers/train_1_3b_generation.sh wan21-t2v-1.3b-generation

# Wan2.1-T2V-14B, 832x480
WAN14B_MODEL_BASE="$WAN14B_MODEL_BASE" \
bash training/launchers/train_14b_generation.sh wan21-t2v-14b-generation
~~~

## Inference

Inference does not read the standalone training-data directories. Generation uses the repository case manifest under `configs/cases/` and the trained checkpoint. Editing in `--source_mode generated` also needs no external dataset. Editing in `--source_mode benchmark` requires the separately downloaded `AnySlider-Bench` source videos; benchmark evaluation uses the source videos recorded in the inference manifests.

### Text-to-video attribute generation

Set CHECKPOINT to a checkpoint produced by the generation command above. Replace `<checkpoint-file>` with the actual file name under `$GENERATION_TRAIN_OUTPUT_ROOT/$GENERATION_TRAIN_RUN_NAME/`:

~~~bash
cd "$ANYSLIDER_ROOT"
export GENERATION_TRAIN_OUTPUT_ROOT="${GENERATION_TRAIN_OUTPUT_ROOT:-$ANYSLIDER_ROOT/models/train_attribute_lora_multi-gen}"
export GENERATION_TRAIN_RUN_NAME="${GENERATION_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute-generation}"
if [ -z "$CHECKPOINT" ]; then
  export CHECKPOINT="$GENERATION_TRAIN_OUTPUT_ROOT/$GENERATION_TRAIN_RUN_NAME/<checkpoint-file>.safetensors"
fi
export GENERATION_ROOT="$ANYSLIDER_ROOT/results/attribute_generation/wan22_generation"

python -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" --master_port=29601 \
  inference/generate.py \
  --cases "$ANYSLIDER_ROOT/configs/cases/attribute_generation.yaml" \
  --checkpoint "$CHECKPOINT" --variant v10-2 \
  --output-root "$GENERATION_ROOT" --scales -4 -2 0 2 4 \
  --num_videos 1 --seed 42 --generation_prompt positive \
  --tau 1.0 --cfg_scale 5.0 --neutral_steps 0 \
  --height 704 --width 1280 --num_frames 37 \
  --num_inference_steps 50 --fps 15 --quality 5 \
  --attribute_token_masking \
  --v9_attribute_pooling false --attribute_to_context none \
  --attribute_context_dim 256 --attribute_context_heads 4 \
  --attribute_context_alpha 0.1 --v9_branch_combination additive \
  --dit_paths \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00001-of-00003.safetensors" \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00002-of-00003.safetensors" \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00003-of-00003.safetensors" \
  --text_encoder_path "$WAN22_T5_PATH" \
  --vae_path "$WAN22_MODEL_BASE/Wan2.2_VAE.pth" \
  --tokenizer_path "$WAN22_MODEL_BASE/google/umt5-xxl" \
  --overwrite
~~~

For Wan2.1-T2V-1.3B or 14B, use the matching checkpoint and base directory, use 832x480 and Wan2.1_VAE.pth, and pass the single-file or six-shard DiT paths accepted by inference/core/generate_core.py.

### AnySlider-Bench video editing

This entry point uses the original benchmark video as the source, samples it to the requested clip length, and applies FlowEdit from the neutral condition to each requested attribute scale.

~~~bash
cd "$ANYSLIDER_ROOT"
export EDIT_TRAIN_OUTPUT_ROOT="${EDIT_TRAIN_OUTPUT_ROOT:-$ANYSLIDER_ROOT/models/train_attribute_lora_multi}"
export EDIT_TRAIN_RUN_NAME="${EDIT_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute}"
if [ -z "$CHECKPOINT" ]; then
  export CHECKPOINT="$EDIT_TRAIN_OUTPUT_ROOT/$EDIT_TRAIN_RUN_NAME/<checkpoint-file>.safetensors"
fi
export EDIT_OUTPUT_ROOT="$ANYSLIDER_ROOT/results/attribute_edit"

python -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" --master_port=29602 \
  inference/edit.py \
  --checkpoint "$CHECKPOINT" --variant v10-2 \
  --case_configs "$ANYSLIDER_BENCH_ROOT/multi_edit_benchmark_200_v2v_cases.yaml" \
  --benchmark_root "$ANYSLIDER_BENCH_ROOT" --source_mode benchmark \
  --prompt_indices -1 --scales -4 -2 0 1 2 3 4 \
  --seed 42 --tau 1.0 --height 704 --width 1280 --num_frames 37 \
  --num_inference_steps 50 --cfg_scale 5.0 --sigma_shift 5.0 \
  --flowedit_n_avg 1 --flowedit_n_min 0 --fps 15 --quality 5 \
  --output_root "$EDIT_OUTPUT_ROOT" \
  --dit_path \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00001-of-00003.safetensors" \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00002-of-00003.safetensors" \
    "$WAN22_MODEL_BASE/diffusion_pytorch_model-00003-of-00003.safetensors" \
  --text_encoder_path "$WAN22_T5_PATH" \
  --vae_path "$WAN22_MODEL_BASE/Wan2.2_VAE.pth" \
  --overwrite
~~~

For a smoke test, add --case_limit 1. A full run should produce 200 cases and one case_manifest.json per case.

## Evaluation

Use evaluation/evaluate.py. The output directory must be new or empty. Generation evaluation writes summary_extended.json; edit evaluation writes summary.json, metrics.csv, and per-case feature files.

### Generation evaluation

~~~bash
cd "$ANYSLIDER_ROOT"
export GENERATION_ROOT="$ANYSLIDER_ROOT/results/attribute_generation/wan22_generation"

python evaluation/evaluate.py \
  --type generation --video-root "$GENERATION_ROOT" \
  --cases "$ANYSLIDER_ROOT/configs/cases/attribute_generation.yaml" \
  --resource-root "$ANYSLIDER_ROOT/evaluation/resources" \
  --out-dir "$ANYSLIDER_ROOT/evaluation_results/generation" \
  --model-scales -4 -2 0 2 4\
  --clip-model "$CLIP_MODEL" --pickscore-model "$PICKSCORE_MODEL" \
  --pickscore-processor "$PICKSCORE_PROCESSOR" --skip-viclip
~~~

Remove --skip-viclip to include ViCLIP.

### AnySlider-Bench edit evaluation

Use --reference-mode source for the benchmark. Preservation is measured against the original benchmark source recorded in each inference manifest; scale 0 is only an internal neutral-generation baseline. The evaluation scale list matches the inference commands above: `-4 -2 0 2 4`.

~~~bash
cd "$ANYSLIDER_ROOT"
export EDIT_TRAIN_OUTPUT_ROOT="${EDIT_TRAIN_OUTPUT_ROOT:-$ANYSLIDER_ROOT/models/train_attribute_lora_multi-1216}"
export EDIT_TRAIN_RUN_NAME="${EDIT_TRAIN_RUN_NAME:-wan22-ti2v-5b-train-attribute}"
if [ -z "$CHECKPOINT" ]; then
  export CHECKPOINT="$EDIT_TRAIN_OUTPUT_ROOT/$EDIT_TRAIN_RUN_NAME/<checkpoint-file>.safetensors"
fi
export EDIT_VIDEO_ROOT="$ANYSLIDER_ROOT/results/attribute_edit/$(basename "$(dirname "$CHECKPOINT")")/$(basename "$CHECKPOINT" .safetensors)/token_level_flowedit"

python evaluation/evaluate.py \
  --type edit --video-root "$EDIT_VIDEO_ROOT" \
  --resource-root "$ANYSLIDER_ROOT/evaluation/resources" \
  --out-dir "$ANYSLIDER_ROOT/evaluation_results/edit_anyslider_bench" \
  --reference-mode source --guidance-mode manifest --quality-prompt edit \
  --model-scales -4 -2 0 2 4\
  --clip-model "$CLIP_MODEL" --pickscore-model "$PICKSCORE_MODEL" \
  --pickscore-processor "$PICKSCORE_PROCESSOR" --skip-viclip
~~~

The edit evaluator validates every case manifest, normalized source video, and requested edited_scale_*.mp4 file. Add --skip-pickscore if PickScore is unavailable; the remaining metrics still run.

## Sanity checks

~~~bash
python -m py_compile training/core/*.py inference/*.py inference/core/*.py evaluation/*.py
for file in training/launchers/*.sh; do bash -n "$file"; done
python inference/generate.py --help
python inference/edit.py --help
python evaluation/evaluate.py --help
~~~

## License

This repository is released under the license in [LICENSE](LICENSE). The Wan checkpoints, evaluation checkpoints, and benchmark source videos have their own licenses and terms; review the corresponding upstream pages before redistribution. If you use AnySlider, please cite the paper linked at the top of this README.
