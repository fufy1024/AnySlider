"""Joint multi-attribute training for supported conditional-LoRA variants.

This is an additive entrypoint: it reuses the original variant module and
logger without changing the existing single-attribute training path.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from attribute_control.conditional_lora import parse_bool_value
from attribute_control.distillation_losses import SUPPORTED_DISTILLATION_LOSSES
from attribute_control.multi_dataset import MultiAttributePromptDataset
from diffsynth.models.utils import load_state_dict
from diffsynth.trainers.utils import launch_training_task, wan_parser
from training.core.attribute_lora import (
    ConditionalLoRATrainingModule,
    VariantLogger,
)
from training.core.configs import resolve_configs


MULTI_ATTRIBUTE_VARIANTS = (
    "t5_attribute_two_branch",
    "kv_attribute_three_branch",
    "t5_three_branch",
    "t5_attribute_three_branch",
    "v8-1",
    "v8-2",
    "v9-1",
    "v9-2",
    "v9-3",
    "v10",
    "v10-2",
)


class ResumableVariantLogger(VariantLogger):
    """Continue epoch numbering without overwriting an existing checkpoint."""

    def __init__(self, output_path, epoch_offset=0, save_every_n_epochs=1):
        super().__init__(output_path)
        self.epoch_offset = int(epoch_offset)
        self.save_every_n_epochs = int(save_every_n_epochs)
        if self.save_every_n_epochs < 1:
            raise ValueError("save_every_n_epochs must be at least 1")

    def save_checkpoint(self, accelerator, model, epoch_id=None, path="", save_steps=None):
        if epoch_id is None:
            return
        epoch = self.epoch_offset + epoch_id + 1
        if epoch % self.save_every_n_epochs != 0:
            return
        checkpoint = Path(self.output_path) / f"epoch-{epoch}.safetensors"
        if checkpoint.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint: {checkpoint}"
            )
        self.save_model(accelerator, model, checkpoint.name)


def checkpoint_epoch(path):
    match = re.fullmatch(r"epoch-(\d+)\.safetensors", Path(path).name)
    if match is None:
        raise ValueError(
            "Cannot infer the initial epoch from checkpoint name "
            f"{Path(path).name!r}; pass --initial_epoch explicitly."
        )
    return int(match.group(1))


def load_adapter_checkpoint(model, path):
    # diffsynth.models.utils.load_state_dict currently expects a string and
    # dispatches by calling ``endswith`` on the supplied path.
    state = load_state_dict(str(path))
    model_state = model.state_dict()
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing = sorted(trainable - set(state))
    unexpected = sorted(set(state) - set(model_state))
    shape_mismatches = sorted(
        name for name, value in state.items()
        if name in model_state and value.shape != model_state[name].shape
    )
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(
            "Resume checkpoint does not match the requested variant: "
            f"missing_trainable={missing[:8]}, unexpected={unexpected[:8]}, "
            f"shape_mismatches={shape_mismatches[:8]}"
        )
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys[:8]}")
    print(f"Loaded {len(state)} adapter tensors from {path}")
    print("Optimizer and scheduler state are not present in legacy checkpoints; reinitializing them.")


def main():
    parser = wan_parser()
    parser.add_argument("--variant", choices=MULTI_ATTRIBUTE_VARIANTS, default="v10-2")
    parser.add_argument(
        "--attribute_configs",
        nargs="+",
        required=True,
        help="YAML paths or glob patterns, e.g. attribute_control/multi/*.yaml",
    )
    parser.add_argument("--adapter_rank", type=int, default=64)
    parser.add_argument("--neutral_fraction", type=float, default=0.25)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--hierarchical_parity_variant", choices=("none", "v1", "v2", "v3", "v4"), default="none")
    parser.add_argument("--hierarchical_gate_init", type=float, default=0.01)
    parser.add_argument("--transferable_control_variant", choices=("none", "v_A1", "v_A1_Dual", "v_A2", "v_B1", "v_C1", "v_D1"), default="none")
    parser.add_argument("--transferable_router_dim", type=int, default=128)
    parser.add_argument("--transferable_router_temperature", type=float, default=1.0)
    parser.add_argument("--transferable_tau_min", type=float, default=0.2)
    parser.add_argument("--transferable_tau_max", type=float, default=3.0)
    parser.add_argument("--transferable_even_power_min", type=float, default=0.5)
    parser.add_argument("--transferable_even_power_max", type=float, default=2.0)
    parser.add_argument("--transferable_even_power_init", type=float, default=1.0)
    parser.add_argument("--transferable_scale_anchor", type=float, default=3.0)
    parser.add_argument("--transferable_semantic_basis_count", type=int, default=8)
    parser.add_argument("--transferable_semantic_topk", type=int, default=2)
    parser.add_argument("--transferable_semantic_basis_rank", type=int, default=None)
    parser.add_argument("--attribute_to_context", choices=("none", "v1", "v2"), default="none")
    parser.add_argument("--attribute_token_masking", action="store_true")
    parser.add_argument("--attribute_context_dim", type=int, default=256)
    parser.add_argument("--attribute_context_heads", type=int, default=4)
    parser.add_argument("--attribute_context_alpha", type=float, default=0.1)
    parser.add_argument("--v9_attribute_pooling", type=parse_bool_value, default=True)
    parser.add_argument("--distillation_loss_variant", choices=SUPPORTED_DISTILLATION_LOSSES, default="original")
    parser.add_argument("--distillation_alpha", type=float, default=1.0)
    parser.add_argument("--distillation_beta", type=float, default=1.0)
    parser.add_argument("--distillation_gamma", type=float, default=1.0)
    parser.add_argument("--distillation_eps", type=float, default=1e-6)
    parser.add_argument("--teacher_anchor_scale", type=float, default=3.0)
    parser.add_argument("--direction_kappa", type=float, default=1.0)
    parser.add_argument("--neutral_consistency_weight", type=float, default=0.0)
    parser.add_argument("--scale_geometry_weight", type=float, default=0.0)
    parser.add_argument("--residual_norm_weight", type=float, default=0.0)
    parser.add_argument(
        "--v9_branch_combination",
        choices=("additive", "multiplicative"),
        default="additive",
    )
    parser.add_argument("--embedding_delta_lr", type=float, default=1e-4)
    parser.add_argument("--scale_batch_size", type=int, default=4)
    parser.add_argument("--scale_range", type=float, nargs=2, default=(0.1, 5.0))
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument(
        "--save_every_n_epochs",
        type=int,
        default=1,
        help=(
            "Save checkpoints at completed global epochs divisible by this "
            "value. The default 1 preserves the original every-epoch behavior."
        ),
    )
    parser.add_argument(
        "--initial_epoch",
        type=int,
        default=None,
        help="Completed epoch count; inferred from epoch-N.safetensors by default.",
    )
    parser.set_defaults(
        lora_base_model=None,
        lora_target_modules=None,
        lora_rank=None,
        trainable_models="",
    )
    args = parser.parse_args()

    config_paths = resolve_configs(args.attribute_configs)
    print("Multi-attribute configs:")
    for path in config_paths:
        print(f"  - {path}")
    dataset = MultiAttributePromptDataset(config_paths, repeat=args.dataset_repeat)
    print(f"Combined samples per epoch: {len(dataset)}")

    model = ConditionalLoRATrainingModule(
        variant=args.variant,
        adapter_rank=args.adapter_rank,
        neutral_fraction=args.neutral_fraction,
        tau=args.tau,
        hierarchical_parity_variant=args.hierarchical_parity_variant,
        hierarchical_gate_init=args.hierarchical_gate_init,
        transferable_control_variant=args.transferable_control_variant,
        transferable_router_dim=args.transferable_router_dim,
        transferable_router_temperature=args.transferable_router_temperature,
        transferable_tau_min=args.transferable_tau_min,
        transferable_tau_max=args.transferable_tau_max,
        transferable_even_power_min=args.transferable_even_power_min,
        transferable_even_power_max=args.transferable_even_power_max,
        transferable_even_power_init=args.transferable_even_power_init,
        transferable_scale_anchor=args.transferable_scale_anchor,
        transferable_semantic_basis_count=args.transferable_semantic_basis_count,
        transferable_semantic_topk=args.transferable_semantic_topk,
        transferable_semantic_basis_rank=args.transferable_semantic_basis_rank,
        attribute_to_context=args.attribute_to_context,
        attribute_token_masking=args.attribute_token_masking,
        attribute_context_dim=args.attribute_context_dim,
        attribute_context_heads=args.attribute_context_heads,
        attribute_context_alpha=args.attribute_context_alpha,
        v9_branch_combination=args.v9_branch_combination,
        v9_attribute_pooling=args.v9_attribute_pooling,
        distillation_loss_variant=args.distillation_loss_variant,
        distillation_alpha=args.distillation_alpha,
        distillation_beta=args.distillation_beta,
        distillation_gamma=args.distillation_gamma,
        distillation_eps=args.distillation_eps,
        teacher_anchor_scale=args.teacher_anchor_scale,
        direction_kappa=args.direction_kappa,
        neutral_consistency_weight=args.neutral_consistency_weight,
        scale_geometry_weight=args.scale_geometry_weight,
        residual_norm_weight=args.residual_norm_weight,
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
        scale_batch_size=args.scale_batch_size,
        scale_range=tuple(args.scale_range),
    )
    initial_epoch = 0
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")
        initial_epoch = (
            args.initial_epoch
            if args.initial_epoch is not None
            else checkpoint_epoch(checkpoint)
        )
        if initial_epoch < 0:
            raise ValueError("--initial_epoch must be non-negative")
        load_adapter_checkpoint(model, checkpoint)
        next_checkpoint_epoch = initial_epoch + 1
        remainder = next_checkpoint_epoch % args.save_every_n_epochs
        if remainder:
            next_checkpoint_epoch += args.save_every_n_epochs - remainder
        print(
            f"Continuing after epoch {initial_epoch}; "
            f"the next checkpoint will be epoch-{next_checkpoint_epoch}.safetensors"
        )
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
    print(f"Training time: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
