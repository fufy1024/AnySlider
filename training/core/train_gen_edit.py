#!/usr/bin/env python3
"""Joint generation/edit training for the V10 conditional-LoRA variants.

This is an additive entrypoint.  It deliberately does not change the legacy
the legacy variant path or checkpoint format.

The generation objective is the existing V10 NCCD velocity distillation.  The
editing objective supervises the velocity *difference* used by FlowEdit:

    delta_v_student(s) = v_student(H(s)) - v_student(H(0))
    delta_v_teacher(s) = sum_i s_i * kappa * (v_pos_i - v_neg_i)

If ``--edit_video_root`` is omitted, both objectives are trained on the
on-the-fly Wan samples used by the original V10 trainer.  If it is supplied,
videos under ``EDIT_VIDEO_ROOT/<attribute_tag>/**`` are mixed with prompt-only
samples and VAE encoded as source latents.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import torch
from PIL import Image
from torch.utils.data import Dataset

from attribute_control.conditional_lora import (
    AttributeConditioningItem,
    parse_bool_value,
)
from attribute_control.multi_dataset import MultiAttributePromptDataset
from diffsynth.trainers.utils import launch_training_task, wan_parser
from training.core.attribute_variants import (  # noqa: E402
    ResumableVariantLogger,
    checkpoint_epoch,
    load_adapter_checkpoint,
)
from training.core.attribute_lora import (
    ConditionalLoRATrainingModule,
)
from training.core.configs import resolve_configs


VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif"}
SUPPORTED_VARIANTS = ("v10", "v10-2")


def _resize_center_crop(frame: Image.Image, height: int, width: int) -> Image.Image:
    frame = frame.convert("RGB")
    source_width, source_height = frame.size
    scale = max(width / source_width, height / source_height)
    resized = frame.resize(
        (round(source_width * scale), round(source_height * scale)),
        Image.Resampling.BILINEAR,
    )
    left = max(0, (resized.width - width) // 2)
    top = max(0, (resized.height - height) // 2)
    return resized.crop((left, top, left + width, top + height))


def load_video_frames(
    path: Path, *, num_frames: int, height: int, width: int
) -> list[Image.Image]:
    """Load a deterministic, uniformly sampled 4n+1-frame training clip."""
    reader = imageio.get_reader(str(path))
    try:
        try:
            frame_count = int(reader.count_frames())
        except Exception:
            frame_count = int(reader.get_length())
        if not math.isfinite(frame_count) or frame_count <= 0:
            frames = [Image.fromarray(frame) for frame in reader]
        else:
            if frame_count < num_frames:
                raise ValueError(
                    f"{path} has {frame_count} frames, fewer than "
                    f"--num_frames={num_frames}"
                )
            if num_frames == 1:
                indices = [0]
            else:
                indices = [
                    round(index * (frame_count - 1) / (num_frames - 1))
                    for index in range(num_frames)
                ]
            frames = [Image.fromarray(reader.get_data(index)) for index in indices]
    finally:
        reader.close()
    if len(frames) < num_frames:
        raise ValueError(
            f"{path} yielded {len(frames)} frames, fewer than {num_frames}"
        )
    return [
        _resize_center_crop(frame, height, width)
        for frame in frames[:num_frames]
    ]


class GenerationEditDataset(Dataset):
    """Mix prompt samples with optional videos, balanced by attribute_tag."""

    def __init__(
        self,
        config_paths: list[str],
        *,
        repeat: int,
        edit_video_root: Path | None,
        edit_video_fraction: float,
        num_frames: int,
        height: int,
        width: int,
        edit_video_mix_mode: str = "all",
        edit_video_generated_fraction: float = 0.5,
    ):
        if num_frames % 4 != 1:
            raise ValueError(
                f"Video editing training requires 4n+1 frames, got {num_frames}"
            )
        if not 0.0 <= edit_video_fraction < 1.0:
            raise ValueError("--edit_video_fraction must be in [0, 1)")
        if edit_video_mix_mode not in {
            "all",
            "balanced",
            "balanced_available",
            "original",
            "generated",
        }:
            raise ValueError(
                "--edit_video_mix_mode must be all, balanced, "
                "balanced_available, original, or generated"
            )
        if not 0.0 <= edit_video_generated_fraction <= 1.0:
            raise ValueError("--edit_video_generated_fraction must be in [0, 1]")
        self.edit_video_generated_fraction = float(edit_video_generated_fraction)

        base = MultiAttributePromptDataset(config_paths, repeat=1)
        generation_samples = [dict(sample) for sample in base.samples]
        for sample in generation_samples:
            sample["training_source"] = "generated"

        samples_by_tag: dict[str, list[dict]] = {}
        for sample in generation_samples:
            samples_by_tag.setdefault(str(sample["attribute_tag"]), []).append(sample)
        video_samples_by_tag: dict[str, list[dict]] = {
            tag: [] for tag in samples_by_tag
        }

        if edit_video_root is not None and edit_video_fraction > 0:
            root = edit_video_root.resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Edit video root not found: {root}")
            manifest = root / "manifest.jsonl"

            if manifest.is_file():
                for line_number, line in enumerate(
                    manifest.read_text(encoding="utf-8").splitlines(), start=1
                ):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    tag = str(row["attribute_tag"])
                    if tag not in samples_by_tag:
                        raise ValueError(
                            f"{manifest}:{line_number}: unknown attribute_tag {tag!r}"
                        )

                    sample_index = int(row["sample_index_within_tag"])
                    candidates = samples_by_tag[tag]
                    if not 0 <= sample_index < len(candidates):
                        raise IndexError(
                            f"{manifest}:{line_number}: sample_index_within_tag="
                            f"{sample_index} is outside [0, {len(candidates)})"
                        )

                    relative_path = Path(str(row["video_path"]))
                    if relative_path.is_absolute() or ".." in relative_path.parts:
                        raise ValueError(
                            f"{manifest}:{line_number}: unsafe video_path "
                            f"{relative_path}"
                        )
                    video_path = (root / relative_path).resolve()
                    if not video_path.is_file():
                        raise FileNotFoundError(
                            f"{manifest}:{line_number}: generated video is "
                            f"missing: {video_path}"
                        )

                    sample = dict(candidates[sample_index])
                    manifest_prompt = str(row.get("prompt_target", ""))
                    if (
                        manifest_prompt
                        and manifest_prompt != str(sample["prompt_target"])
                    ):
                        raise ValueError(
                            f"{manifest}:{line_number}: prompt_target no longer "
                            f"matches the YAML sample for {tag!r}"
                        )
                    sample.update(
                        training_source="video",
                        video_path=str(video_path),
                        source_kind=str(row.get("source_kind", "generated")),
                    )
                    video_samples_by_tag[tag].append(sample)
            else:
                tag_offsets = {tag: 0 for tag in samples_by_tag}
                unmatched: list[Path] = []
                for video_path in sorted(root.rglob("*")):
                    if (
                        not video_path.is_file()
                        or video_path.suffix.lower() not in VIDEO_SUFFIXES
                    ):
                        continue
                    relative_parent = (
                        video_path.relative_to(root).parent.as_posix()
                    )
                    matching_tags = [
                        tag
                        for tag in samples_by_tag
                        if relative_parent == tag
                        or relative_parent.startswith(f"{tag}/")
                    ]
                    if matching_tags:
                        longest = max(len(tag) for tag in matching_tags)
                        matching_tags = [
                            tag for tag in matching_tags if len(tag) == longest
                        ]
                    if len(matching_tags) != 1:
                        unmatched.append(video_path)
                        continue

                    tag = matching_tags[0]
                    candidates = samples_by_tag[tag]
                    sample = dict(
                        candidates[tag_offsets[tag] % len(candidates)]
                    )
                    tag_offsets[tag] += 1
                    sample.update(
                        training_source="video",
                        video_path=str(video_path.resolve()),
                        source_kind="generated",
                    )
                    video_samples_by_tag[tag].append(sample)

                if unmatched:
                    preview = ", ".join(str(path) for path in unmatched[:3])
                    raise ValueError(
                        "Every edit video must live below its complete nested "
                        "<attribute_tag> directory. Unmatched/ambiguous examples: "
                        f"{preview}"
                    )

        samples = list(generation_samples)
        selected_video_samples: list[dict] = []
        if edit_video_fraction > 0:
            if edit_video_root is None:
                raise ValueError(
                    "--edit_video_fraction > 0 requires --edit_video_root. "
                    "Use the gen/edit launch script to generate the cache first."
                )

            missing_tags = [
                tag
                for tag, tag_samples in video_samples_by_tag.items()
                if not tag_samples
            ]
            if missing_tags:
                preview = ", ".join(missing_tags[:5])
                raise ValueError(
                    "Generated edit videos do not cover every attribute_tag; "
                    f"missing {len(missing_tags)} tag(s), including: {preview}"
                )

            desired = max(
                1,
                round(
                    len(generation_samples)
                    * edit_video_fraction
                    / (1.0 - edit_video_fraction)
                ),
            )
            tags = sorted(samples_by_tag)
            if desired < len(tags):
                minimum = len(tags) / (
                    len(generation_samples) + len(tags)
                )
                raise ValueError(
                    f"edit_video_fraction={edit_video_fraction:g} yields only "
                    f"{desired} videos for {len(tags)} attributes; use at least "
                    f"{minimum:.6f} for complete balanced coverage"
                )

            base_quota, remainder = divmod(desired, len(tags))
            extra_tags = set(
                sorted(
                    tags,
                    key=lambda tag: (
                        -len(video_samples_by_tag[tag]),
                        tag,
                    ),
                )[:remainder]
            )
            quotas = {
                tag: base_quota + int(tag in extra_tags)
                for tag in tags
            }
            if edit_video_mix_mode == "balanced":
                kind_pools = {}
                for tag in tags:
                    pools = {"original": [], "generated": []}
                    for sample in video_samples_by_tag[tag]:
                        kind = str(sample.get("source_kind", "generated"))
                        if kind not in pools:
                            raise ValueError(
                                f"{tag}: unsupported source_kind={kind!r}; "
                                "expected original or generated"
                            )
                        pools[kind].append(sample)
                    if not pools["original"] or not pools["generated"]:
                        raise ValueError(
                            f"{tag}: balanced edit-video mixing requires both "
                            "original and generated videos"
                        )
                    kind_pools[tag] = pools

                # Allocate the requested generated fraction exactly over the
                # selected edit-video quota. 0.25 means generated:original = 1:3.
                target_generated = round(desired * self.edit_video_generated_fraction)
                raw_generated = {
                    tag: quotas[tag] * self.edit_video_generated_fraction
                    for tag in tags
                }
                generated_quota = {tag: int(raw_generated[tag]) for tag in tags}
                remaining_generated = target_generated - sum(generated_quota.values())
                remainder_tags = sorted(
                    tags,
                    key=lambda tag: (
                        -(raw_generated[tag] - generated_quota[tag]),
                        tag,
                    ),
                )
                for tag in remainder_tags:
                    if remaining_generated <= 0:
                        break
                    if generated_quota[tag] < quotas[tag]:
                        generated_quota[tag] += 1
                        remaining_generated -= 1
                if remaining_generated != 0:
                    raise RuntimeError(
                        "Cannot construct the requested generated/original split "
                        f"for desired={desired}, generated_fraction="
                        f"{self.edit_video_generated_fraction:g}, quotas={quotas}"
                    )

                for tag in tags:
                    quota = quotas[tag]
                    n_generated = generated_quota[tag]
                    n_original = quota - n_generated
                    pools = kind_pools[tag]
                    selected_video_samples.extend(
                        dict(pools["original"][index % len(pools["original"])])
                        for index in range(n_original)
                    )
                    selected_video_samples.extend(
                        dict(pools["generated"][index % len(pools["generated"])])
                        for index in range(n_generated)
                    )
            elif edit_video_mix_mode == "balanced_available":
                # Merged datasets may contain attributes with no real source
                # video. Those attributes must use Wan-generated source clips;
                # attributes with both source kinds retain the requested
                # generated/original split.
                kind_pools = {}
                for tag in tags:
                    pools = {"original": [], "generated": []}
                    for sample in video_samples_by_tag[tag]:
                        kind = str(sample.get("source_kind", "generated"))
                        if kind not in pools:
                            raise ValueError(
                                f"{tag}: unsupported source_kind={kind!r}; "
                                "expected original or generated"
                            )
                        pools[kind].append(sample)
                    if not pools["generated"]:
                        raise ValueError(
                            f"{tag}: balanced_available requires at least one "
                            "generated source video"
                        )
                    kind_pools[tag] = pools

                sourceful_tags = [
                    tag for tag in tags if kind_pools[tag]["original"]
                ]
                target_generated = round(
                    sum(quotas[tag] for tag in sourceful_tags)
                    * self.edit_video_generated_fraction
                )
                raw_generated = {
                    tag: quotas[tag] * self.edit_video_generated_fraction
                    for tag in sourceful_tags
                }
                generated_quota = {
                    tag: int(raw_generated[tag]) for tag in sourceful_tags
                }
                remaining_generated = target_generated - sum(
                    generated_quota.values()
                )
                remainder_tags = sorted(
                    sourceful_tags,
                    key=lambda tag: (
                        -(raw_generated[tag] - generated_quota[tag]),
                        tag,
                    ),
                )
                for tag in remainder_tags:
                    if remaining_generated <= 0:
                        break
                    if generated_quota[tag] < quotas[tag]:
                        generated_quota[tag] += 1
                        remaining_generated -= 1
                if remaining_generated != 0:
                    raise RuntimeError(
                        "Cannot construct balanced_available generated quota: "
                        f"desired={desired}, generated_fraction="
                        f"{self.edit_video_generated_fraction:g}"
                    )

                for tag in tags:
                    quota = quotas[tag]
                    pools = kind_pools[tag]
                    if not pools["original"]:
                        n_generated = quota
                        n_original = 0
                    else:
                        n_generated = generated_quota[tag]
                        n_original = quota - n_generated
                    selected_video_samples.extend(
                        dict(pools["original"][index % len(pools["original"])])
                        for index in range(n_original)
                    )
                    selected_video_samples.extend(
                        dict(pools["generated"][index % len(pools["generated"])])
                        for index in range(n_generated)
                    )
            elif edit_video_mix_mode in {"original", "generated"}:
                selected_kind = edit_video_mix_mode
                for tag in tags:
                    pool = [
                        sample
                        for sample in video_samples_by_tag[tag]
                        if str(sample.get("source_kind", "generated")) == selected_kind
                    ]
                    if not pool:
                        raise ValueError(
                            f"{tag}: no {selected_kind} videos available in edit manifest"
                        )
                    selected_video_samples.extend(
                        dict(pool[index % len(pool)])
                        for index in range(quotas[tag])
                    )
            else:
                for tag in tags:
                    pool = video_samples_by_tag[tag]
                    selected_video_samples.extend(
                        dict(pool[index % len(pool)])
                        for index in range(quotas[tag])
                    )
            samples.extend(selected_video_samples)

        self.samples = samples
        self.combinations = self.samples
        self.repeat = int(repeat)
        self.num_frames = int(num_frames)
        self.height = int(height)
        self.width = int(width)

        selected_counts: dict[str, int] = {}
        for sample in selected_video_samples:
            tag = str(sample["attribute_tag"])
            selected_counts[tag] = selected_counts.get(tag, 0) + 1
        balance = "none"
        if selected_counts:
            counts = list(selected_counts.values())
            balance = f"{min(counts)}-{max(counts)}"
        source_counts: dict[str, int] = {}
        for sample in selected_video_samples:
            kind = str(sample.get("source_kind", "generated"))
            source_counts[kind] = source_counts.get(kind, 0) + 1
        print(
            "GenerationEditDataset: "
            f"prompt={len(generation_samples)}, "
            f"video={len(selected_video_samples)}, repeat={self.repeat}, "
            f"video_per_attribute={balance}, source_mix={source_counts}"
        )

    def __len__(self) -> int:
        return len(self.samples) * self.repeat

    def __getitem__(self, index: int) -> dict:
        sample = dict(self.samples[index % len(self.samples)])
        video_path = sample.pop("video_path", None)
        if video_path is not None:
            sample["video"] = load_video_frames(
                Path(video_path),
                num_frames=self.num_frames,
                height=self.height,
                width=self.width,
            )
        return sample


class GenerationEditV10TrainingModule(ConditionalLoRATrainingModule):
    """V10 trainer with FlowEdit-compatible differential supervision."""

    def __init__(
        self,
        *,
        generation_loss_weight: float = 1.0,
        edit_difference_loss_weight: float = 0.5,
        edit_zero_loss_weight: float = 1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.generation_loss_weight = float(generation_loss_weight)
        self.edit_difference_loss_weight = float(edit_difference_loss_weight)
        self.edit_zero_loss_weight = float(edit_zero_loss_weight)
        if min(
            self.generation_loss_weight,
            self.edit_difference_loss_weight,
            self.edit_zero_loss_weight,
        ) < 0:
            raise ValueError("Generation/edit loss weights must be non-negative")
        if self.generation_loss_weight == self.edit_difference_loss_weight == 0:
            raise ValueError("At least one of generation/edit loss weights must be positive")

    def forward_preprocess(self, data):
        target, positive, negative = super().forward_preprocess(data)
        source_video = data.get("video")
        if source_video is not None:
            self.pipe.load_models_to_device(["vae"])
            video_tensor = self.pipe.preprocess_video(source_video)
            source_latents = self.pipe.vae.encode(
                video_tensor,
                device=self.pipe.device,
                tiled=True,
                tile_size=(30, 52),
                tile_stride=(15, 26),
            ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
            target["edit_input_latents"] = source_latents
        return target, positive, negative

    def _forward_v10(self, target, positive, negative):
        attributes = target.pop("v10_attributes")
        prompt_mask = target.pop("v10_positive_prompt_mask")
        axis_contexts = target.pop("v10_axis_contexts")
        source_latents = target.pop("edit_input_latents", None)
        attribute_count = len(attributes)
        if attribute_count < 1:
            raise RuntimeError("V10 received an empty attribute set")
        if attribute_count > 1 and len(axis_contexts) != attribute_count:
            raise RuntimeError("V10 teacher axes do not match the attributes")

        models = {
            name: getattr(self.pipe, name)
            for name in self.pipe.in_iteration_models
        }
        with torch.no_grad():
            target.update(models)
            positive.update(models)
            negative.update(models)
            max_t = int(
                target.get("max_timestep_boundary", 1)
                * self.pipe.scheduler.num_train_timesteps
            )
            min_t = int(
                target.get("min_timestep_boundary", 0)
                * self.pipe.scheduler.num_train_timesteps
            )
            timestep = self.pipe.scheduler.timesteps[
                torch.randint(min_t, max_t, (1,))
            ].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
            if source_latents is None:
                source_latents = self.pipe.sample(inputs=target)
            target["input_latents"] = source_latents
            x_t = self.pipe.scheduler.add_noise(
                source_latents, target["noise"], timestep
            )
            for item in (target, positive, negative):
                item["latents"] = x_t

            self.conditioning.enabled = False
            self.conditioning.attribute_conditions.clear()
            v_base = self.pipe.model_fn(**target, timestep=timestep)
            if attribute_count == 1:
                v_pos = self.pipe.model_fn(**positive, timestep=timestep)
                v_neg = self.pipe.model_fn(**negative, timestep=timestep)
                directions = [self.direction_kappa * (v_pos - v_neg)]
            else:
                directions = []
                for positive_context, negative_context in axis_contexts:
                    axis_positive = dict(target)
                    axis_negative = dict(target)
                    axis_positive["context"] = positive_context
                    axis_negative["context"] = negative_context
                    v_pos = self.pipe.model_fn(**axis_positive, timestep=timestep)
                    v_neg = self.pipe.model_fn(**axis_negative, timestep=timestep)
                    directions.append(self.direction_kappa * (v_pos - v_neg))

            scale_sets = self._sample_v10_scale_sets(
                attribute_count, self.pipe.scale_batch_size
            )
            teacher = v_base.expand(
                self.pipe.scale_batch_size, *v_base.shape[1:]
            ).float()
            scale_shape = (self.pipe.scale_batch_size,) + (1,) * (v_base.ndim - 1)
            for scales, direction in zip(scale_sets, directions):
                teacher = teacher + scales.reshape(scale_shape) * direction.float()

        student = dict(positive)
        student["context"] = positive["context"].expand(
            self.pipe.scale_batch_size, -1, -1
        )
        student["latents"] = x_t.expand(
            self.pipe.scale_batch_size, -1, -1, -1, -1
        )
        conditions = []
        for scales, item in zip(scale_sets, attributes):
            conditions.append(
                AttributeConditioningItem(
                    lambdas=scales,
                    attribute_feature=item["feature"],
                    attribute_text=item["positive"],
                    attribute_feature_mask=item["feature_mask"],
                    attribute_token_masking=True,
                    attribute_alignment=item["alignment"],
                    attribute_context_mask=prompt_mask,
                )
            )
        self.conditioning.attribute_conditions = conditions
        self.conditioning.record_residuals = self.residual_norm_weight > 0
        self.conditioning.residual_records.clear()
        student["context"] = self.output_adapter(student["context"])
        self.conditioning.enabled = True
        predicted = self.pipe.model_fn(**student, timestep=timestep)

        active_count = torch.zeros(
            self.pipe.scale_batch_size,
            device=self.pipe.device,
            dtype=torch.long,
        )
        for scales in scale_sets:
            active_count += scales.ne(0).long()
        zero_mask = active_count.eq(0)
        active_mask = ~zero_mask
        if zero_mask.any():
            neutral_target = v_base.expand(int(zero_mask.sum()), *v_base.shape[1:])
            zero_loss = torch.nn.functional.mse_loss(
                predicted[zero_mask].float(), neutral_target.detach().float()
            )
        else:
            zero_loss = predicted.new_zeros((), dtype=torch.float32)
        if attribute_count == 1:
            kd_loss = torch.nn.functional.mse_loss(
                predicted.float(), teacher.detach()
            )
            compositional_loss = predicted.new_zeros((), dtype=torch.float32)
        else:
            single_mask = active_count.eq(1)
            joint_mask = active_count.ge(2)
            if not single_mask.any() or not joint_mask.any():
                raise RuntimeError("V10 multi-attribute batch lacks single/joint rows")
            kd_loss = torch.nn.functional.mse_loss(
                predicted[single_mask].float(), teacher[single_mask].detach()
            )
            compositional_loss = torch.nn.functional.mse_loss(
                predicted[joint_mask].float(), teacher[joint_mask].detach()
            )

        # FlowEdit uses v(H(s)) - v(H(0)); it is defined only when both
        # neutral and active rows are present in this scale minibatch.
        if zero_mask.any() and active_mask.any():
            predicted_zero = predicted[zero_mask].float().mean(dim=0, keepdim=True)
            student_delta = predicted[active_mask].float() - predicted_zero
            teacher_delta = (
                teacher[active_mask]
                - v_base.float().expand(int(active_mask.sum()), *v_base.shape[1:])
            )
            edit_difference_loss = torch.nn.functional.mse_loss(
                student_delta, teacher_delta.detach()
            )
        else:
            edit_difference_loss = predicted.new_zeros((), dtype=torch.float32)

        generation_loss = kd_loss + self.distillation_beta * compositional_loss
        loss = self.generation_loss_weight * generation_loss
        loss = loss + self.edit_difference_loss_weight * edit_difference_loss
        loss = loss + (
            self.edit_zero_loss_weight * self.distillation_alpha * zero_loss
        )
        training_weight = self.pipe.scheduler.training_weight(timestep)
        loss = loss * training_weight
        if self.residual_norm_weight > 0:
            branch_ratio = self._branch_residual_norm_loss(
                self.conditioning.residual_records
            )
            loss = loss + self.residual_norm_weight * branch_ratio * training_weight
        return loss


def build_parser():
    parser = wan_parser()
    parser.add_argument("--variant", choices=SUPPORTED_VARIANTS, default="v10-2")
    parser.add_argument("--attribute_configs", nargs="+", required=True)
    parser.add_argument(
        "--tokenizer_path",
        default=None,
        help="Optional local Hugging Face tokenizer directory.",
    )
    parser.add_argument("--adapter_rank", type=int, default=64)
    parser.add_argument("--neutral_fraction", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--attribute_token_masking", action="store_true")
    parser.add_argument("--attribute_context_dim", type=int, default=256)
    parser.add_argument("--attribute_context_heads", type=int, default=4)
    parser.add_argument("--attribute_context_alpha", type=float, default=0.1)
    parser.add_argument("--v9_attribute_pooling", type=parse_bool_value, default=False)
    parser.add_argument(
        "--v9_branch_combination",
        choices=("additive", "multiplicative"),
        default="additive",
    )
    parser.add_argument("--distillation_loss_variant", choices=("nccd",), default="nccd")
    parser.add_argument("--distillation_alpha", type=float, default=1.0)
    parser.add_argument("--distillation_beta", type=float, default=1.0)
    parser.add_argument("--direction_kappa", type=float, default=1.0)
    parser.add_argument("--neutral_consistency_weight", type=float, default=0.0)
    parser.add_argument("--scale_geometry_weight", type=float, default=0.0)
    parser.add_argument("--residual_norm_weight", type=float, default=0.0)
    parser.add_argument("--embedding_delta_lr", type=float, default=1e-4)
    parser.add_argument("--scale_batch_size", type=int, default=4)
    parser.add_argument("--scale_range", type=float, nargs=2, default=(0.0, 5.0))
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--save_every_n_epochs", type=int, default=1)
    parser.add_argument("--initial_epoch", type=int, default=None)
    parser.add_argument("--edit_video_root", type=Path, default=None)
    parser.add_argument("--edit_video_fraction", type=float, default=0.0)
    parser.add_argument("--edit_video_generated_fraction", type=float, default=0.5)
    parser.add_argument(
        "--edit_video_mix_mode",
        choices=(
            "all",
            "balanced",
            "balanced_available",
            "original",
            "generated",
        ),
        default="all",
        help=(
            "How to sample edit videos. 'balanced' requires manifest rows "
            "with source_kind=original/generated and splits the selected "
            "video quota evenly; 'balanced_available' allows source-less "
            "attributes to use generated-only clips; original/generated select "
            "one source kind only."
        ),
    )
    parser.add_argument("--generation_loss_weight", type=float, default=1.0)
    parser.add_argument("--edit_difference_loss_weight", type=float, default=0.5)
    parser.add_argument("--edit_zero_loss_weight", type=float, default=1.0)
    parser.set_defaults(
        lora_base_model=None,
        lora_target_modules=None,
        lora_rank=None,
        trainable_models="",
    )
    return parser


def main():
    args = build_parser().parse_args()
    config_paths = resolve_configs(args.attribute_configs)
    print("Generation/edit multi-attribute configs:")
    for path in config_paths:
        print(f"  - {path}")
    dataset = GenerationEditDataset(
        config_paths,
        repeat=args.dataset_repeat,
        edit_video_root=args.edit_video_root,
        edit_video_fraction=args.edit_video_fraction,
        edit_video_mix_mode=args.edit_video_mix_mode,
        edit_video_generated_fraction=args.edit_video_generated_fraction,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
    )
    model = GenerationEditV10TrainingModule(
        variant=args.variant,
        adapter_rank=args.adapter_rank,
        neutral_fraction=args.neutral_fraction,
        tau=args.tau,
        attribute_token_masking=args.attribute_token_masking,
        attribute_context_dim=args.attribute_context_dim,
        attribute_context_heads=args.attribute_context_heads,
        attribute_context_alpha=args.attribute_context_alpha,
        v9_branch_combination=args.v9_branch_combination,
        v9_attribute_pooling=args.v9_attribute_pooling,
        distillation_loss_variant=args.distillation_loss_variant,
        distillation_alpha=args.distillation_alpha,
        distillation_beta=args.distillation_beta,
        direction_kappa=args.direction_kappa,
        neutral_consistency_weight=args.neutral_consistency_weight,
        scale_geometry_weight=args.scale_geometry_weight,
        residual_norm_weight=args.residual_norm_weight,
        generation_loss_weight=args.generation_loss_weight,
        edit_difference_loss_weight=args.edit_difference_loss_weight,
        edit_zero_loss_weight=args.edit_zero_loss_weight,
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models="",
        lora_base_model=None,
        lora_target_modules=None,
        lora_rank=None,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        tokenizer_path=args.tokenizer_path,
        scale_batch_size=args.scale_batch_size,
        scale_range=tuple(args.scale_range),
    )

    initial_epoch = 0
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        initial_epoch = (
            args.initial_epoch
            if args.initial_epoch is not None
            else checkpoint_epoch(checkpoint)
        )
        load_adapter_checkpoint(model, checkpoint)
    elif args.initial_epoch is not None:
        raise ValueError("--initial_epoch requires --resume_from_checkpoint")

    started = time.time()
    launch_training_task(
        dataset,
        model,
        ResumableVariantLogger(
            args.output_path,
            epoch_offset=initial_epoch,
            save_every_n_epochs=args.save_every_n_epochs,
        ),
        args=args,
    )
    print(f"Generation/edit training time: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
