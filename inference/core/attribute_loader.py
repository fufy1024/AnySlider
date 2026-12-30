"""Unified inference entrypoint for the conditional-LoRA variants."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from attribute_control.conditional_lora import (
    AttributeContextFusion,
    ConditioningState,
    T5OutputAdapter,
    build_attribute_token_alignment,
    build_attribute_token_mask,
    install_cross_attention_adapters,
    masked_mean_pool,
    parse_bool_value,
    remove_attribute_from_prompt,
)
ROOT = Path(__file__).resolve().parents[2]
MODEL_ROOT = Path("/mnt/bn/fufengy-lf/huggingface_models/Wan2.1-T2V-1.3B")
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, paintings, "
    "worst quality, low quality, JPEG artifacts, ugly, incomplete, poorly drawn "
    "hands, poorly drawn faces, deformed, disfigured, fused fingers, still picture, "
    "messy background."
)

VARIANTS = {
    "t5_two_branch": dict(slug="v1-t5-two-branch", location="t5", branches=2, attribute=False),
    "kv_two_branch": dict(slug="v2-kv-two-branch", location="kv", branches=2, attribute=False),
    "t5_attribute_two_branch": dict(slug="v3-t5-attribute", location="t5", branches=2, attribute=True),
    "kv_three_branch": dict(slug="v4-kv-three-branch", location="kv", branches=3, attribute=False),
    "kv_attribute_three_branch": dict(slug="v5-kv-attribute-three-branch", location="kv", branches=3, attribute=True),
    "t5_three_branch": dict(slug="v6-t5-three-branch", location="t5", branches=3, attribute=False),
    "t5_attribute_three_branch": dict(slug="v7-t5-attribute-three-branch", location="t5", branches=3, attribute=True),
    "v8-1": dict(slug="v8-1-t5-raw-product", location="t5", branches=2, attribute=False, product="raw"),
    "v8-2": dict(slug="v8-2-t5-normalized-product", location="t5", branches=2, attribute=False, product="normalized"),
    "v9-1": dict(slug="v9-1-gated-pooled-context", location="t5", branches=3, attribute=True, contextual="v9-1"),
    "v9-2": dict(slug="v9-2-attribute-query-context", location="t5", branches=3, attribute=True, contextual="v9-2"),
    "v9-3": dict(slug="v9-3-context-film", location="t5", branches=3, attribute=True, contextual="v9-3"),
    "v10": dict(slug="v10-neutral-anchored-parity", location="t5", branches=3, attribute=True, contextual="v10"),
    "v10-2": dict(slug=" per-attribute-neutral", location="t5", branches=3, attribute=True, contextual="v10-2"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--checkpoint", help="Defaults to the numerically latest epoch for the variant.")
    parser.add_argument(
        "--pos_prompt",
        "--prompt",
        dest="pos_prompt",
        default="a portrait of a white old woman",
        help=(
            "Positive attribute prompt fed to the trained student branch. "
            "--prompt is retained as a backward-compatible alias."
        ),
    )
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument(
        "--attribute",
        default="old",
        help="Attribute text used by variants 3, 5, and 7 (for example: old or young).",
    )
    parser.add_argument("--scales", type=float, nargs="+", default=[-3.0, -1.0, 0.0, 1.0, 3.0])
    parser.add_argument("--rank", type=int, help="Adapter rank; inferred from checkpoint when omitted.")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--hierarchical_parity_variant", choices=("none", "v1", "v2", "v3", "v4"), default="none")
    parser.add_argument("--hierarchical_gate_init", type=float, default=0.01)
    parser.add_argument(
        "--attribute_context_prompt",
        default=None,
        help=(
            "De-attributed context. Defaults to removing --attribute from --pos_prompt; "
            "pass the neutral prompt when the attribute phrase contains the entity."
        ),
    )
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
    parser.add_argument(
        "--v9_branch_combination",
        choices=("additive", "multiplicative"),
        default="additive",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument(
        "--neutral_steps",
        type=int,
        default=0,
        help=(
            "Use scale=0 for the first K denoising steps, then switch to the "
            "requested scale. Zero preserves the original inference path."
        ),
    )
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--dit_path", type=Path, default=MODEL_ROOT / "diffusion_pytorch_model.safetensors")
    parser.add_argument("--text_encoder_path", type=Path, default=MODEL_ROOT / "models_t5_umt5-xxl-enc-bf16.pth")
    parser.add_argument("--vae_path", type=Path, default=MODEL_ROOT / "Wan2.1_VAE.pth")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no_vram_management", action="store_true")
    return parser.parse_args()


def latest_checkpoint(spec) -> Path:
    directory = ROOT / "models/train_attribute_lora" / f"Wan2.1-T2V-1.3B-{spec['slug']}"
    candidates = []
    for path in directory.glob("epoch-*.safetensors"):
        match = re.fullmatch(r"epoch-(\d+)\.safetensors", path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise FileNotFoundError(f"No epoch checkpoint found in {directory}")
    return max(candidates)[1]


def infer_rank(weights) -> int:
    keys = [key for key in weights if key.endswith("adapter.neutral.down.weight")]
    if not keys:
        raise ValueError("Checkpoint has no adapter.neutral.down.weight tensor")
    ranks = {weights[key].shape[0] for key in keys}
    if len(ranks) != 1:
        raise ValueError(f"Inconsistent adapter ranks in checkpoint: {sorted(ranks)}")
    return ranks.pop()


@torch.no_grad()
def encode_attribute(pipe, text: str):
    pipe.load_models_to_device(["text_encoder"])
    ids, mask = pipe.prompter.tokenizer(text, return_mask=True, add_special_tokens=True)
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    context = pipe.text_encoder(ids, mask)
    return masked_mean_pool(context, mask)

@torch.no_grad()
def encode_attribute_tokens(pipe, text: str):
    pipe.load_models_to_device(["text_encoder"])
    ids, mask = pipe.prompter.tokenizer(
        text,
        return_mask=True,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    if not torch.all(mask.bool().any(dim=1)):
        raise ValueError("attribute produced no valid T5 tokens")
    return pipe.text_encoder(ids, mask), mask

@torch.no_grad()
def encode_context(pipe, text: str):
    pipe.load_models_to_device(["text_encoder"])
    ids, mask = pipe.prompter.tokenizer(
        text, return_mask=True, add_special_tokens=True
    )
    ids, mask = ids.to(pipe.device), mask.to(pipe.device)
    return pipe.text_encoder(ids, mask), mask


@torch.no_grad()
def encode_attribute_condition(pipe, attribute: str, context_prompt: str | None, fusion):
    attribute_feature = encode_attribute(pipe, attribute)
    if fusion is None:
        return attribute_feature
    if not context_prompt:
        raise ValueError("attribute_context_prompt is required when fusion is enabled")
    context_tokens, context_mask = encode_context(pipe, context_prompt)
    return fusion(attribute_feature, context_tokens, context_mask)


def load_variant(pipe, args, checkpoint: Path, prompt_unit_class):
    spec = VARIANTS[args.variant]
    weights = load_file(str(checkpoint), device="cpu")
    rank = args.rank or infer_rank(weights)
    attribute_token_masking = bool(
        getattr(args, "attribute_token_masking", False)
    )
    contextual_mode = spec.get("contextual", "none")
    v9_branch_combination = str(
        getattr(args, "v9_branch_combination", "additive")
    ).lower()
    if v9_branch_combination not in ("additive", "multiplicative"):
        raise ValueError(
            "--v9_branch_combination must be additive or multiplicative"
        )
    if v9_branch_combination != "additive" and contextual_mode != "v9-2":
        raise ValueError(
            "multiplicative V9 branch combination is supported only by v9-2"
        )
    v9_attribute_pooling = parse_bool_value(getattr(args, "v9_attribute_pooling", True))
    if attribute_token_masking and not spec["attribute"]:
        raise ValueError(
            "attribute_token_masking requires an attribute-conditioned variant"
        )
    if contextual_mode != "none" and not attribute_token_masking:
        raise ValueError("V9/V10 variants require --attribute_token_masking")
    if contextual_mode == "none" and not v9_attribute_pooling:
        raise ValueError(
            "--v9_attribute_pooling 0 is valid only for contextual variants"
        )
    state = ConditioningState(
        enabled=False,
        attribute_token_masking=attribute_token_masking,
        attribute_text=str(args.attribute) if spec["attribute"] else None,
    )
    pipe._conditional_adapter_calls = 0
    hierarchical_mode = getattr(args, "hierarchical_parity_variant", "none")
    hierarchical_variants = (
        "t5_three_branch", "t5_attribute_three_branch", "v9-2",
    )
    if hierarchical_mode != "none" and args.variant not in hierarchical_variants:
        raise ValueError(
            "Hierarchical parity is supported only by V6 "
            "(t5_three_branch), masked V7 (t5_attribute_three_branch), "
            "and V9-2"
        )
    if (
        hierarchical_mode != "none"
        and args.variant == "t5_attribute_three_branch"
        and not attribute_token_masking
    ):
        raise ValueError(
            "Hierarchical V7 requires --attribute_token_masking"
        )
    transferable_mode = getattr(args, "transferable_control_variant", "none")
    if transferable_mode != "none":
        transferable_variants = (
            "t5_three_branch", "t5_attribute_three_branch",
        )
        if args.variant not in transferable_variants:
            raise ValueError(
                "Transferable control is supported only by V6 "
                "(t5_three_branch) and masked V7 (t5_attribute_three_branch)"
            )
        if hierarchical_mode != "none":
            raise ValueError(
                "Transferable and hierarchical parity variants are mutually exclusive"
            )
        if args.variant == "t5_attribute_three_branch" and not attribute_token_masking:
            raise ValueError(
                "Transferable V7 requires --attribute_token_masking"
            )
    common = dict(
        rank=rank,
        three_branch=spec["branches"] == 3,
        attribute_conditioned=spec["attribute"],
        tau=args.tau,
    )

    fusion_mode = getattr(args, "attribute_to_context", "none")
    if contextual_mode != "none" and fusion_mode != "none":
        raise ValueError(
            "V9 has built-in context conditioning; use --attribute_to_context none"
        )
    fusion_prefix = "attribute_context_fusion."
    fusion_weights = {
        key[len(fusion_prefix):]: value
        for key, value in weights.items()
        if key.startswith(fusion_prefix)
    }
    if fusion_mode != "none" and not spec["attribute"]:
        raise ValueError(
            "Attribute-to-context fusion is supported only by variants 3, 5, and 7"
        )
    if fusion_mode == "none" and fusion_weights:
        raise ValueError(
            "Checkpoint contains attribute-context fusion weights; pass "
            "--attribute_to_context v1 or v2"
        )
    if fusion_mode != "none":
        if not fusion_weights:
            raise ValueError(
                "Fusion was requested but the checkpoint has no "
                "attribute_context_fusion weights"
            )
        fusion = AttributeContextFusion(
            pipe.text_encoder.dim,
            fusion_mode,
            hidden_dim=args.attribute_context_dim,
            num_heads=args.attribute_context_heads,
            alpha=args.attribute_context_alpha,
        )
        result = fusion.load_state_dict(fusion_weights, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        fusion.to(device=pipe.device, dtype=pipe.torch_dtype).eval()
        state.attribute_context_fusion = fusion

    if spec["attribute"]:
        context_prompt = getattr(args, "attribute_context_prompt", None)
        needs_context = (
            state.attribute_context_fusion is not None
            or contextual_mode not in ("none", "v10", "v10-2")
        )
        if needs_context and not context_prompt:
            positive_prompt = getattr(args, "pos_prompt", None)
            if not positive_prompt:
                raise ValueError(
                    "Context-conditioned variants require "
                    "--attribute_context_prompt when no pos_prompt is available"
                )
            context_prompt = remove_attribute_from_prompt(
                positive_prompt, args.attribute
            )
        if contextual_mode != "none" and not v9_attribute_pooling:
            feature, feature_mask = encode_attribute_tokens(pipe, args.attribute)
            state.attribute_feature = feature
            state.attribute_feature_mask = feature_mask
        else:
            state.attribute_feature = encode_attribute_condition(
                pipe, args.attribute, context_prompt, state.attribute_context_fusion
            )
            state.attribute_feature_mask = None
        if contextual_mode not in ("none", "v10", "v10-2"):
            context_tokens, context_mask = encode_context(pipe, context_prompt)
            state.attribute_context_tokens = context_tokens
            state.attribute_context_mask = context_mask
    state.lambdas = torch.tensor(
        [args.scales[0]], device=pipe.device, dtype=torch.float32
    )

    output_adapter = None
    if spec["location"] == "t5":
        output_adapter = T5OutputAdapter(
            pipe.text_encoder.dim,
            state,
            product_mode=spec.get("product"),
            hierarchical_parity_variant=hierarchical_mode,
            hierarchical_gate_init=getattr(args, "hierarchical_gate_init", 0.01),
            transferable_control_variant=transferable_mode,
            v9_branch_combination=v9_branch_combination,
            transferable_router_dim=getattr(args, "transferable_router_dim", 128),
            transferable_router_temperature=getattr(args, "transferable_router_temperature", 1.0),
            transferable_tau_min=getattr(args, "transferable_tau_min", 0.2),
            transferable_tau_max=getattr(args, "transferable_tau_max", 3.0),
            transferable_even_power_min=getattr(args, "transferable_even_power_min", 0.5),
            transferable_even_power_max=getattr(args, "transferable_even_power_max", 2.0),
            transferable_even_power_init=getattr(args, "transferable_even_power_init", 1.0),
            transferable_scale_anchor=getattr(args, "transferable_scale_anchor", 3.0),
            transferable_semantic_basis_count=getattr(args, "transferable_semantic_basis_count", 8),
            transferable_semantic_topk=getattr(args, "transferable_semantic_topk", 2),
            transferable_semantic_basis_rank=getattr(args, "transferable_semantic_basis_rank", None),
            contextual_variant=contextual_mode,
            attribute_context_dim=getattr(args, "attribute_context_dim", 256),
            attribute_context_heads=getattr(args, "attribute_context_heads", 4),
            attribute_context_alpha=getattr(args, "attribute_context_alpha", 0.1),
            v9_attribute_pooling=v9_attribute_pooling,
            **common,
        )
        prefix = "output_adapter."
        adapter_weights = {
            key[len(prefix):]: value
            for key, value in weights.items()
            if key.startswith(prefix)
        }
        result = output_adapter.load_state_dict(adapter_weights, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        output_adapter.to(device=pipe.device, dtype=pipe.torch_dtype).eval()
    else:
        install_cross_attention_adapters(
            pipe.dit,
            state,
            condition_dim=pipe.text_encoder.dim if spec["attribute"] else None,
            **common,
        )
        prefix = "pipe.dit."
        dit_weights = {
            key[len(prefix):]: value
            for key, value in weights.items()
            if key.startswith(prefix)
        }
        result = pipe.dit.load_state_dict(dit_weights, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint keys: {result.unexpected_keys[:10]}")
        missing_adapter = [key for key in result.missing_keys if ".adapter." in key]
        if missing_adapter:
            raise RuntimeError(f"Missing adapter weights: {missing_adapter[:10]}")

        base_model_fn = pipe.model_fn

        def positive_only_model_fn(*fn_args, **fn_kwargs):
            # cfg_merge=False keeps positive and negative model calls separate.
            state.enabled = fn_kwargs.get("context") is getattr(pipe, "_conditional_positive_context", None)
            if state.enabled:
                pipe._conditional_adapter_calls += 1
            try:
                return base_model_fn(*fn_args, **fn_kwargs)
            finally:
                state.enabled = False

        pipe.model_fn = positive_only_model_fn

    class ConditionalPromptEmbedder(prompt_unit_class):
        """Encode both CFG sides explicitly and adapt only the positive side."""

        def __init__(self, adapter=None):
            super().__init__()
            self.output_adapter = adapter
            # PipelineUnitRunner in this checkout supplies ``positive=None``
            # to both sides of a seperate_cfg unit. Take over the two branches
            # so their identities cannot be lost.
            self.take_over = True
            self.seperate_cfg = False

        def process(self, inference_pipe, inputs_shared, inputs_posi, inputs_nega):
            inference_pipe.load_models_to_device(self.onload_model_names)
            if state.attribute_token_masking:
                prompt = inference_pipe.prompter.process_prompt(
                    inputs_posi["prompt"], positive=True
                )
                conditions = state.attribute_conditions
                if contextual_mode in ("v10", "v10-2"):
                    _, prompt_context_mask = inference_pipe.prompter.tokenizer(
                        prompt, return_mask=True, add_special_tokens=True
                    )
                    prompt_context_mask = prompt_context_mask.to(
                        inference_pipe.device
                    )
                    if conditions:
                        for condition in conditions:
                            condition.attribute_context_mask = prompt_context_mask
                    else:
                        state.attribute_context_mask = prompt_context_mask
                if conditions:
                    for condition in conditions:
                        if contextual_mode != "none" and not v9_attribute_pooling:
                            condition.attribute_alignment = build_attribute_token_alignment(
                                inference_pipe.prompter.tokenizer,
                                prompt,
                                condition.attribute_text,
                                device=inference_pipe.device,
                                require_match=True,
                            )
                            condition.attribute_mask = None
                        else:
                            condition.attribute_mask = build_attribute_token_mask(
                                inference_pipe.prompter.tokenizer,
                                prompt,
                                condition.attribute_text,
                                device=inference_pipe.device,
                                require_match=True,
                            )
                            condition.attribute_alignment = None
                elif contextual_mode != "none" and not v9_attribute_pooling:
                    state.attribute_alignment = build_attribute_token_alignment(
                        inference_pipe.prompter.tokenizer,
                        prompt,
                        state.attribute_text,
                        device=inference_pipe.device,
                        require_match=True,
                    )
                    state.attribute_mask = None
                else:
                    state.attribute_mask = build_attribute_token_mask(
                        inference_pipe.prompter.tokenizer,
                        prompt,
                        state.attribute_text,
                        device=inference_pipe.device,
                        require_match=True,
                    )
                    state.attribute_alignment = None
            positive_context = inference_pipe.prompter.encode_prompt(
                inputs_posi["prompt"], positive=True, device=inference_pipe.device
            )
            if self.output_adapter is not None:
                neutral_steps = int(getattr(args, "neutral_steps", 0))
                if neutral_steps > 0:
                    scale_holders = _conditioning_scale_holders(state)
                    target_lambdas = [
                        holder.lambdas for holder in scale_holders
                    ]
                    try:
                        for holder, target in zip(scale_holders, target_lambdas):
                            holder.lambdas = torch.zeros_like(target)
                        neutral_context = self.output_adapter(positive_context)
                    finally:
                        for holder, target in zip(scale_holders, target_lambdas):
                            holder.lambdas = target
                    active_context = self.output_adapter(positive_context)
                    inference_pipe._conditional_neutral_context = neutral_context
                    inference_pipe._conditional_active_context = active_context
                    positive_context = neutral_context
                    inference_pipe._conditional_adapter_calls += 2
                else:
                    # Preserve the legacy path when disabled: one Adapter call
                    # and exactly the same positive context as before.
                    inference_pipe._conditional_neutral_context = None
                    inference_pipe._conditional_active_context = None
                    positive_context = self.output_adapter(positive_context)
                    inference_pipe._conditional_adapter_calls += 1
            inputs_posi["context"] = positive_context
            inference_pipe._conditional_positive_context = positive_context

            if inputs_shared["cfg_scale"] != 1:
                inputs_nega["context"] = inference_pipe.prompter.encode_prompt(
                    inputs_nega["negative_prompt"],
                    positive=False,
                    device=inference_pipe.device,
                )
            return inputs_shared, inputs_posi, inputs_nega

    pipe._conditional_uses_prompt_adapter = output_adapter is not None
    pipe.units = [
        ConditionalPromptEmbedder(output_adapter) if isinstance(unit, prompt_unit_class) else unit
        for unit in pipe.units
    ]
    return state, rank


def _conditioning_scale_holders(state):
    """Return every conditioning object whose lambda follows the step schedule."""
    conditions = getattr(state, "attribute_conditions", None)
    holders = list(conditions) if conditions else [state]
    if any(holder.lambdas is None for holder in holders):
        raise RuntimeError("Conditional scale has not been populated")
    return holders


def validate_neutral_steps(neutral_steps: int, num_inference_steps: int) -> None:
    if neutral_steps < 0:
        raise ValueError("--neutral_steps must be non-negative")
    if neutral_steps > num_inference_steps:
        raise ValueError(
            f"--neutral_steps={neutral_steps} exceeds "
            f"--num_inference_steps={num_inference_steps}"
        )


def build_neutral_step_callback(pipe, state, neutral_steps, num_inference_steps):
    """Build a scale/context switch for the denoising loop.

    T5 variants cache scale-zero and requested-scale prompt embeddings before
    denoising and this callback switches the positive context. KV variants read
    lambdas inside every DiT call, so the callback switches their state instead.
    """
    neutral_steps = int(neutral_steps)
    num_inference_steps = int(num_inference_steps)
    validate_neutral_steps(neutral_steps, num_inference_steps)
    if neutral_steps == 0:
        return None

    holders = _conditioning_scale_holders(state)
    target_lambdas = [holder.lambdas.detach().clone() for holder in holders]
    pipe._conditional_neutral_context = None
    pipe._conditional_active_context = None

    def denoising_step_callback(
        progress_id, total_steps, inputs_shared, inputs_posi, inputs_nega
    ):
        if total_steps != num_inference_steps:
            raise RuntimeError(
                "Denoising schedule length changed after neutral_steps "
                f"validation: expected {num_inference_steps}, got {total_steps}"
            )
        use_neutral = progress_id < neutral_steps
        neutral_context = getattr(pipe, "_conditional_neutral_context", None)
        active_context = getattr(pipe, "_conditional_active_context", None)
        if getattr(pipe, "_conditional_uses_prompt_adapter", False):
            if neutral_context is None or active_context is None:
                raise RuntimeError(
                    "Prompt Adapter did not prepare neutral/active contexts"
                )
            inputs_posi["context"] = (
                neutral_context if use_neutral else active_context
            )
            return

        # Cross-attention (KV) variants apply their adapter in every DiT call.
        for holder, target in zip(holders, target_lambdas):
            holder.lambdas = torch.zeros_like(target) if use_neutral else target

    return denoising_step_callback


def scale_name(value: float) -> str:
    return f"{value:g}".replace("-", "neg").replace(".", "p")


def main():
    args = parse_args()
    # Keep heavyweight DiffSynth imports after argument parsing so --help works
    # even on login nodes where optional inference dependencies are unavailable.
    from diffsynth import save_video
    from diffsynth.pipelines.wan_video_new import (
        ModelConfig,
        WanVideoPipeline,
        WanVideoUnit_PromptEmbedder,
    )

    spec = VARIANTS[args.variant]
    checkpoint = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(spec)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir = args.output_dir or ROOT / "results_infer/attribute_lora" / spec["slug"]
    if output_dir.name != checkpoint.stem:
        output_dir = output_dir / checkpoint.stem
    if args.v9_branch_combination != "additive":
        output_dir = output_dir / f"branches-{args.v9_branch_combination}"
    if args.hierarchical_parity_variant != "none":
        output_dir = output_dir / f"hierarchical-{args.hierarchical_parity_variant}"
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[
            ModelConfig(path=str(args.dit_path)),
            ModelConfig(path=str(args.text_encoder_path)),
            ModelConfig(path=str(args.vae_path)),
        ],
    )
    # Conditional-LoRA does not use the legacy embedding-delta path. The
    # customized WanPrompter in this checkout expects these attributes and
    # uses is_train=True for its ordinary text-encoding branch.
    pipe.text_encoder.is_train = True
    pipe.text_encoder.use_embedding_delta = False
    pipe.text_encoder.embedding_delta = None
    pipe.text_encoder.token_delta_mask = None
    pipe.text_encoder.pattern_target = None
    state, rank = load_variant(pipe, args, checkpoint, WanVideoUnit_PromptEmbedder)
    if not args.no_vram_management:
        pipe.enable_vram_management()

    validate_neutral_steps(args.neutral_steps, args.num_inference_steps)
    if args.neutral_steps > 0:
        output_dir = output_dir / f"neutral_steps-{args.neutral_steps}"
        output_dir.mkdir(parents=True, exist_ok=True)
    print(f"variant={args.variant} checkpoint={checkpoint} rank={rank} output_dir={output_dir}")
    for scale in args.scales:
        state.lambdas = torch.tensor([scale], device=pipe.device, dtype=torch.float32)
        step_callback = build_neutral_step_callback(
            pipe, state, args.neutral_steps, args.num_inference_steps
        )
        pipe._conditional_adapter_calls = 0
        video = pipe(
            prompt=args.pos_prompt,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            cfg_scale=args.cfg_scale,
            cfg_merge=False,
            tiled=True,
            denoising_step_callback=step_callback,
        )
        if pipe._conditional_adapter_calls == 0:
            raise RuntimeError(
                "Conditional adapter was not called; refusing to save an uncontrolled result."
            )
        print(
            f"scale={scale:g} conditional_adapter_calls={pipe._conditional_adapter_calls}"
        )
        path = output_dir / f"{spec['slug']}_scale-{scale_name(scale)}_seed-{args.seed}.mp4"
        save_video(video, str(path), fps=args.fps, quality=args.quality)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
