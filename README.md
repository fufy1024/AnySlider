# AnySlider

AnySlider 是基于 DiffSynth 的 Wan 视频属性控制仓库。仓库只保留三类功能入口：训练、推理和评分；模型权重、ViCLIP/PickScore 等大文件以及大规模生成结果放在仓库外。

## 目录结构

```text
training/launchers/   训练启动器
training/core/       训练实现与源视频/清单准备
inference/           生成与编辑推理入口
evaluation/          生成/编辑评分入口
configs/cases/       评测 case 清单
attribute_control/   属性训练数据配置
tools/               数据构建和可视化工具
data/                训练示例数据
models/              本地模型输出目录
results/             本地生成结果目录
```

仓库根目录不再保留历史方法的独立入口；历史数据目录名保留，是为了不破坏已有 YAML、checkpoint 和结果的对应关系。

## 1. 安装

```bash
cd /mnt/bn/fufengy-lf/codes/AnySlider-all
conda create -n anyslider python=3.10 -y
conda activate anyslider
python -m pip install --upgrade pip
python -m pip install --force-reinstall \
  torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install -e .
```

设置 Wan2.2-TI2V-5B 模型根目录：

```bash
export WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}"
export WAN22_MODEL_BASE="${WAN22_MODEL_BASE:-$WAN_MODEL_ROOT}"
export WAN13B_MODEL_BASE="${WAN13B_MODEL_BASE:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B}"
export WAN14B_MODEL_BASE="${WAN14B_MODEL_BASE:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-14B}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# Wan2.2 模型有的发布包使用 .pth.3，有的使用 .pth；启动器会自动选择存在的文件。
if [[ -s "$WAN22_MODEL_BASE/models_t5_umt5-xxl-enc-bf16.pth.3" ]]; then
  export WAN22_T5_PATH="$WAN22_MODEL_BASE/models_t5_umt5-xxl-enc-bf16.pth.3"
else
  export WAN22_T5_PATH="$WAN22_MODEL_BASE/models_t5_umt5-xxl-enc-bf16.pth"
fi
```

该目录需要包含 3 个 DiT shard、UMT5 encoder、`Wan2.2_VAE.pth` 和 `google/umt5-xxl/`。5B 必须使用 Wan2.2 的 48-channel VAE。三套 Wan 基模和评分模型的完整清单见下一节。

### 1.1 模型与外部资源清单

训练和推理时只需要选择与目标模型对应的一套 Wan 基模；1.3B、5B、14B 不需要同时加载。运行 evaluation 时，再额外加载 CLIP/PickScore 等评分模型。

#### Wan 训练/推理基模

| 用途 | 环境变量 | 必需文件 | 说明 |
|---|---|---|---|
| Wan2.1-T2V-1.3B | `WAN13B_MODEL_BASE` | `diffusion_pytorch_model.safetensors`、`models_t5_umt5-xxl-enc-bf16.pth`、`Wan2.1_VAE.pth`、`google/umt5-xxl/` | 832×480；VAE 必须是同一 Wan2.1 版本 |
| Wan2.2-TI2V-5B | `WAN22_MODEL_BASE` | `diffusion_pytorch_model-00001-of-00003.safetensors` 至 `00003`、`models_t5_umt5-xxl-enc-bf16.pth` 或 `.pth.3`、`Wan2.2_VAE.pth`、`google/umt5-xxl/` | 1280×704；必须使用 48-channel `Wan2.2_VAE.pth` |
| Wan2.1-T2V-14B | `WAN14B_MODEL_BASE` | `diffusion_pytorch_model-00001-of-00006.safetensors` 至 `00006`、`models_t5_umt5-xxl-enc-bf16.pth`、`Wan2.1_VAE.pth`、`google/umt5-xxl/` | 832×480；VAE 必须是同一 Wan2.1 版本 |

默认本地路径为：

```text
/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B/
/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B/
/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-14B/
```

5B 的 T5 encoder 路径在命令中使用 `$WAN22_T5_PATH`，不要手写不存在的 `.pth.3`；训练启动器会在 `.pth.3` 和 `.pth` 之间自动选择。`Wan2.1_VAE.pth` 与 `Wan2.2_VAE.pth` 不能混用。训练采用同一套基模计算 loss，不需要额外的 teacher DiT、image encoder、motion controller、VACE 或 audio encoder。

#### 训练输出 checkpoint

训练得到的 `epoch-*.safetensors` 是 AnySlider 的属性控制 adapter/embedding 权重，不是完整 Wan 基模。推理时必须同时提供：

1. 与训练一致的 Wan DiT shard；
2. 与训练一致的 T5 encoder、tokenizer 和 VAE；
3. 训练输出的 `epoch-*.safetensors`。

例如 5B 编辑模型：

```text
models/train_attribute_lora_multi-1216/<run-name>/epoch-100.safetensors
```

#### Evaluation 评分模型

| 指标/用途 | 默认路径 | 是否必需 |
|---|---|---|
| CLIP 图像-文本/属性控制指标 | `/mnt/bn/fufengy-lf/huggingface_models/clip-vit-base-patch32` | 必需，除非不运行 evaluation |
| PickScore 模型 | `/mnt/bn/fufengy-lf/huggingface_models/PickScore_v1` | 默认必需；可用 `--skip-pickscore` 跳过 |
| PickScore processor/tokenizer | `/mnt/bn/fufengy-lf/huggingface_models/CLIP-ViT-H-14-laion2B-s32B-b79K` | 计算 PickScore 时必需 |
| ViCLIP checkpoint | `/mnt/bn/fufengy-lf/huggingface_models/ViCLIP/ViClip-InternVid-10M-FLT.pth` | 可选；不使用时加 `--skip-viclip` |
| ViCLIP BPE vocabulary | 由 `openai-clip` 包提供的 `bpe_simple_vocab_16e6.txt.gz` | 计算 ViCLIP 时必需 |
| LPIPS backbone | `/mnt/bn/fufengy-lf/huggingface_models/alexnet-owt-7be5be79.pth`（文件名固定） | 编辑评分必需；运行时由 `lpips.LPIPS(net="alex")` 从 Torch cache 读取 |

当前机器已检查到以上 Wan/CLIP/PickScore/ViCLIP 目录和文件。LPIPS 权重不是通过 `--lpips-model` 传入，而是由 `lpips` 在初始化 AlexNet 时从 Torch cache 读取；如果使用离线环境，必须提前把 `alexnet-owt-7be5be79.pth` 放入 Torch cache。

推荐统一设置评分模型路径：

```bash
export CLIP_MODEL="${CLIP_MODEL:-/mnt/bn/fufengy-lf/huggingface_models/clip-vit-base-patch32}"
export PICKSCORE_MODEL="${PICKSCORE_MODEL:-/mnt/bn/fufengy-lf/huggingface_models/PickScore_v1}"
export PICKSCORE_PROCESSOR="${PICKSCORE_PROCESSOR:-/mnt/bn/fufengy-lf/huggingface_models/CLIP-ViT-H-14-laion2B-s32B-b79K}"
export VICLIP_CHECKPOINT="${VICLIP_CHECKPOINT:-/mnt/bn/fufengy-lf/huggingface_models/ViCLIP/ViClip-InternVid-10M-FLT.pth}"
```

Edit-benchmark 另外需要 `AnySlider-Bench/` 中的原始视频、`multi_edit_benchmark_200_v2v_cases.yaml`、`evaluation/resources/guidance/` 中的 guidance 文件；这些是数据/协议资源，不是神经网络模型。

## 2. 训练

所有模型均使用仓库默认的 `v10-2` 训练实现。scale 采样按每个 scale row 独立执行 Bernoulli 抽样：`scale=0` 的概率为 0.2，其他 scale 的概率为 0.8；这个概率不通过 `scale_batch_size` 计算，因此修改 batch size 不会改变单个 scale row 的概率。

固定设置如下：

| 模型 | 数据 | 分辨率 | VAE | 学习率 |
|---|---|---|---|---:|
| Wan2.1-T2V-1.3B | 生成/编辑 | 832×480 | 对应 `Wan2.1_VAE.pth` | 1e-4 |
| Wan2.2-TI2V-5B | 生成/编辑 | 1280×704 | 48-channel `Wan2.2_VAE.pth` | 5e-5 |
| Wan2.1-T2V-14B | 生成/编辑 | 832×480 | 对应 `Wan2.1_VAE.pth` | 5e-5 |

编辑训练读取原视频时会执行等比 resize + center crop 到目标分辨率；原始视频不会以不匹配的尺寸直接进入 VAE。

### 2.1 Edit-benchmark：生成-编辑联合训练

编辑配置固定为：`generation_loss_weight=1.0`、`edit_difference_loss_weight=0.5`、`edit_zero_loss_weight=1.0`。总体样本比例是生成:编辑 = 0.25:0.75；编辑内部由 `balanced` manifest 选择生成视频:原始视频 = 0.25:0.75。数据来自 `attribute_control/multi-edit-benchmark-1208/*.yaml`。

```bash
cd /mnt/bn/fufengy-lf/codes/AnySlider-all
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# 5B: 1280x704, lr=5e-5, 48-channel Wan2.2 VAE
export WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-edit-benchmark-1208/*.yaml" \
GENERATION_LOSS_WEIGHT=1.0 \
EDIT_DIFFERENCE_LOSS_WEIGHT=0.5 \
EDIT_VIDEO_FRACTION=0.75 \
EDIT_VIDEO_GENERATED_FRACTION=0.25 \
bash training/launchers/train_5b_edit_benchmark.sh \
  wan22-ti2v-5b-multi-edit-benchmark-1208-gen25-original75

# 1.3B: 832x480, lr=1e-4
WAN13B_MODEL_BASE="/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B" \
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-edit-benchmark-1208/*.yaml" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
bash training/launchers/train_1_3b_edit_benchmark.sh \
  wan21-t2v-1.3b-multi-edit-benchmark-1208-gen25-original75

# 14B: 832x480, lr=5e-5
WAN14B_MODEL_BASE="/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-14B" \
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-edit-benchmark-1208/*.yaml" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
bash training/launchers/train_14b_edit_benchmark.sh \
  wan21-t2v-14b-multi-edit-benchmark-1208-gen25-original75
```

三个编辑模型默认保存到 `models/train_attribute_lora_multi-1216/`。

### 2.2 Tokendial：只训练生成能力

Tokendial 是单属性数据，因此 `L_composition=0`，实际使用：

```text
L = 1.0 * L_KD + 1.0 * L_neutral
```

对应 `generation_loss_weight=1.0`、`edit_difference_loss_weight=0.0`、`edit_video_fraction=0`。三个模型均使用 `attribute_control/multi-tokendial-1201/*.yaml`，默认保存到 `models/train_attribute_lora_multi-gen-1216/`。

```bash
cd /mnt/bn/fufengy-lf/codes/AnySlider-all
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# 1.3B: 832x480, lr=1e-4
WAN13B_MODEL_BASE="/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B" \
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-tokendial-1201/*.yaml" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
bash training/launchers/train_1_3b_generation.sh \
  wan21-t2v-1.3b-multi-tokendial-1201-generation

# 5B: 1280x704, lr=5e-5, 48-channel Wan2.2 VAE
export WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}"
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-tokendial-1201/*.yaml" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
bash training/launchers/train_5b_generation.sh \
  wan22-ti2v-5b-multi-tokendial-1201-generation

# 14B: 832x480, lr=5e-5
WAN14B_MODEL_BASE="/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-14B" \
ATTRIBUTE_CONFIGS_PATTERN="$PWD/attribute_control/multi-tokendial-1201/*.yaml" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC_PER_NODE=8 \
bash training/launchers/train_14b_generation.sh \
  wan21-t2v-14b-multi-tokendial-1201-generation
```

## 3. 推理

### 3.1 属性生成

```bash
CHECKPOINT="${CHECKPOINT:-$PWD/models/train_attribute_lora_multi-gen-1216/wan22-ti2v-5b-multi-tokendial-1201-generation/epoch-225.safetensors}"
CASES="$PWD/configs/cases/attribute_generation.yaml"
export WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29601 \
  inference/generate.py \
  --cases "$CASES" \
  --checkpoint "$CHECKPOINT" \
  --output-root "$PWD/results/attribute_generation/run" \
  --scales -4 -2 0 1 2 3 \
  --num_videos 1 --seed 42 --generation_prompt positive \
  --tau 1.0 --cfg_scale 5.0 --neutral_steps 0 \
  --height 704 --width 1280 --num_frames 37 \
  --num_inference_steps 50 --fps 15 --quality 5 \
  --attribute_token_masking \
  --v9_attribute_pooling false --attribute_to_context none \
  --attribute_context_dim 256 --attribute_context_heads 4 \
  --attribute_context_alpha 0.1 --v9_branch_combination additive \
  --dit_paths "$WAN_MODEL_ROOT/diffusion_pytorch_model-00001-of-00003.safetensors" \
              "$WAN_MODEL_ROOT/diffusion_pytorch_model-00002-of-00003.safetensors" \
              "$WAN_MODEL_ROOT/diffusion_pytorch_model-00003-of-00003.safetensors" \
  --text_encoder_path "$WAN22_T5_PATH" \
  --vae_path "$WAN_MODEL_ROOT/Wan2.2_VAE.pth" \
  --tokenizer_path "$WAN_MODEL_ROOT/google/umt5-xxl" \
  --overwrite
```

### 3.2 AnySlider-Bench 编辑推理

`AnySlider-Bench/` 是本仓库的真实视频编辑 benchmark。当前版本包含 8 个概念、40 个属性、40 个原始视频，`multi-edit-benchmark-1208` 展开为 200 个 video-attribute case。推理可直接读取 benchmark 自带的 `AnySlider-Bench/multi_edit_benchmark_200_v2v_cases.yaml`；训练使用的 `attribute_control/multi-edit-benchmark-1208/*.yaml` 与它指向同一批原始视频。

编辑入口使用 `--source_mode benchmark` 时不会重新生成 `source_wan.mp4`，而是：

1. 读取 YAML 对应的 AnySlider-Bench 原始视频；
2. 采样 37 帧并 resize + center crop 到 5B 的 1280×704；
3. 将同一份规范化原视频作为 FlowEdit 的输入，生成所有属性 scale；
4. 在 `case_manifest.json` 中同时记录规范化 `source_video` 和原始 `input_video`。

```bash
cd /mnt/bn/fufengy-lf/codes/AnySlider-all
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export WAN_MODEL_ROOT="${WAN_MODEL_ROOT:-/mnt/bn/fufengy-lf/huggingface_models/Wan2.2-TI2V-5B}"
export CHECKPOINT="${CHECKPOINT:-$PWD/models/train_attribute_lora_multi-1216/wan22-ti2v-5b-multi-edit-benchmark-1208-gen25-original75/epoch-100.safetensors}"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29602 \
  inference/edit.py \
  --checkpoint "$CHECKPOINT" \
  --variant v10-2 \
  --case_configs "$PWD/AnySlider-Bench/multi_edit_benchmark_200_v2v_cases.yaml" \
  --benchmark_root "$PWD/AnySlider-Bench" \
  --source_mode benchmark \
  --prompt_indices -1 \
  --scales -4 -2 1 3 \
  --seed 42 --tau 1.0 \
  --height 704 --width 1280 --num_frames 37 \
  --num_inference_steps 50 --cfg_scale 5.0 --sigma_shift 5.0 \
  --flowedit_n_avg 1 --flowedit_n_min 0 --fps 15 --quality 5 \
  --output_root "$PWD/results/attribute_edit" \
  --dit_path \
    "$WAN_MODEL_ROOT/diffusion_pytorch_model-00001-of-00003.safetensors" \
    "$WAN_MODEL_ROOT/diffusion_pytorch_model-00002-of-00003.safetensors" \
    "$WAN_MODEL_ROOT/diffusion_pytorch_model-00003-of-00003.safetensors" \
  --text_encoder_path "$WAN22_T5_PATH" \
  --vae_path "$WAN_MODEL_ROOT/Wan2.2_VAE.pth" \
  --overwrite
```

完整 200-case 结果位于：

```text
results/attribute_edit/wan22-ti2v-5b-multi-edit-benchmark-1208-gen25-original75/epoch-100/token_level_flowedit/
```

`--source_mode generated` 仅用于没有 `source_video` 字段的 prompt-only YAML；AnySlider-Bench 评测必须使用 `benchmark`。

## 4. 评分

评分统一从 `evaluation/evaluate.py` 进入。评分资源放在 `evaluation/resources/`；CLIP、PickScore 和 ViCLIP 权重通过参数或环境变量指定。ViCLIP 未配置时可以显式加 `--skip-viclip`。

### 4.1 生成结果

生成评分只适用于 `inference/generate.py` 产生的 T2V case，不是 AnySlider-Bench 编辑评分。

```bash
GENERATION_VIDEO_ROOT="$PWD/results/attribute_generation/run"
python evaluation/evaluate.py \
  --type generation \
  --video-root "$GENERATION_VIDEO_ROOT" \
  --cases configs/cases/attribute_generation.yaml \
  --resource-root "$PWD/evaluation/resources" \
  --out-dir "$PWD/evaluation_results/generation_run" \
  --model-scales -4 -2 0 1 2 3 \
  --clip-model "$CLIP_MODEL" \
  --pickscore-model "$PICKSCORE_MODEL" \
  --pickscore-processor "$PICKSCORE_PROCESSOR" \
  --skip-viclip
```

### 4.2 AnySlider-Bench 编辑评分

编辑 benchmark 必须使用 `--reference-mode source`，这样 LPIPS preservation 和编辑轨迹都以 AnySlider-Bench 原始视频为参考；`scale0` 只适合把模型生成的 scale 0 当作内部基线的实验，不是本 benchmark 的原视频参考。

```bash
EDIT_VIDEO_ROOT="$PWD/results/attribute_edit/wan22-ti2v-5b-multi-edit-benchmark-1208-gen25-original75/epoch-100/token_level_flowedit"
python evaluation/evaluate.py \
  --type edit \
  --video-root "$EDIT_VIDEO_ROOT" \
  --resource-root "$PWD/evaluation/resources" \
  --out-dir "$PWD/evaluation_results/edit_anyslider_bench_5b_epoch100" \
  --reference-mode source \
  --guidance-mode manifest \
  --quality-prompt edit \
  --model-scales -4 -2 0 1 2 3 4 \
  --clip-model "$CLIP_MODEL" \
  --pickscore-model "$PICKSCORE_MODEL" \
  --pickscore-processor "$PICKSCORE_PROCESSOR" \
  --skip-viclip
```

该命令会发现并校验 200 个 `case_manifest.json`，使用 manifest 中的 AnySlider-Bench source prompt 和正/负编辑 prompt，最后输出 `evaluation_results/edit_anyslider_bench_5b_epoch100/summary.json`。如果配置了 ViCLIP，则去掉 `--skip-viclip` 并设置 `VICLIP_CHECKPOINT`；如果配置了 PickScore，则会同时计算 PickScore。

### 4.3 PickScore 兼容性和失败重跑

仓库中的 PickScore 适配代码位于 `evaluation/generation.py`。它显式调用 PickScore CLIP 的 `vision_model/text_model` 及投影层，兼容 `transformers` 返回 `BaseModelOutputWithPooling` 的版本；因此不需要修改视频路径，也不需要重新生成视频。该适配不改变 PickScore 的计算公式：仍然对归一化的图像/文本 embedding 计算 `exp(logit_scale) * image @ text.T`。

如果评分已经打印到 `[260/260]`，但在最后的 PickScore 阶段报错，说明视频和基础编辑指标已经处理完成，只需使用新的、空的输出目录重新运行评分；不要复用上一次留下的半成品目录：

```bash
python evaluation/evaluate.py \
  --type edit \
  --video-root "$EDIT_VIDEO_ROOT" \
  --resource-root "$PWD/evaluation/resources" \
  --out-dir "$PWD/evaluation_results/edit_anyslider_bench_5b_epoch100_pickscore_fixed" \
  --reference-mode source \
  --guidance-mode manifest \
  --quality-prompt edit \
  --model-scales -4 -2 0 1 2 3 4 \
  --clip-model "$CLIP_MODEL" \
  --pickscore-model "$PICKSCORE_MODEL" \
  --pickscore-processor "$PICKSCORE_PROCESSOR" \
  --skip-viclip
```

如果只需要控制编辑、LPIPS 等基础指标而暂时不计算 PickScore，可以增加 `--skip-pickscore`；但最终结果中不会包含 PickScore。评分输出目录必须是不存在或空目录。

编辑 score 需要输入目录中的每个 case 都包含：`case_manifest.json`、规范化的 `source_benchmark.mp4`、以及所有请求的 `edited_scale_*.mp4`。评分结果目录必须为空或不存在。

如果 benchmark 源视频不在仓库内，可以把 `--benchmark_root` 指向外部的 AnySlider-Bench 根目录；YAML 中的 `AnySlider-Bench/tv2v-priority-originals/...` 会自动映射到该根目录。

## 5. 检查

```bash
python -m py_compile training/core/*.py inference/*.py inference/core/*.py evaluation/*.py
for file in training/launchers/*.sh; do bash -n "$file"; done
python inference/generate.py --help
python inference/edit.py --help
python evaluation/evaluate.py --help
```
