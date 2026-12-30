"""Train the conditional-LoRA attribute-edit variants."""

from __future__ import annotations

import time

import torch
from omegaconf import OmegaConf

from attribute_control.base import PromptCombinationDataset
from attribute_control.conditional_lora import (
    AttributeConditioningItem,
    AttributeContextFusion,
    ConditioningState,
    T5OutputAdapter,
    build_attribute_token_alignment,
    build_attribute_token_mask,
    install_cross_attention_adapters,
    masked_mean_pool,
    parse_bool_value,
)
from attribute_control.distillation_losses import (
    SUPPORTED_DISTILLATION_LOSSES,
    linear_teacher,
    loss_v4,
    loss_v6,
    loss_v7,
    loss_v12,
    loss_v13,
    parity_teacher,
)
from diffsynth.trainers.utils import ModelLogger, launch_training_task, wan_parser
from training.core.train_base import WanTrainingModule


VARIANTS = {
    "t5_two_branch": dict(location="t5", branches=2, attribute=False),
    "kv_two_branch": dict(location="kv", branches=2, attribute=False),
    "t5_attribute_two_branch": dict(location="t5", branches=2, attribute=True),
    "kv_three_branch": dict(location="kv", branches=3, attribute=False),
    "kv_attribute_three_branch": dict(location="kv", branches=3, attribute=True),
    "t5_three_branch": dict(location="t5", branches=3, attribute=False),
    "t5_attribute_three_branch": dict(location="t5", branches=3, attribute=True),
    "v8-1": dict(location="t5", branches=2, attribute=False, product="raw"),
    "v8-2": dict(location="t5", branches=2, attribute=False, product="normalized"),
    "v9-1": dict(location="t5", branches=3, attribute=True, contextual="v9-1"),
    "v9-2": dict(location="t5", branches=3, attribute=True, contextual="v9-2"),
    "v9-3": dict(location="t5", branches=3, attribute=True, contextual="v9-3"),
    "v10": dict(location="t5", branches=3, attribute=True, contextual="v10"),
    "v10-2": dict(location="t5", branches=3, attribute=True, contextual="v10-2"),
}

V10_VARIANTS = ("v10", "v10-2")

class VariantLogger(ModelLogger):
    def save_checkpoint(self, accelerator, model, epoch_id=None, path="", save_steps=None):
        if epoch_id is None:
            return
        self.save_model(accelerator, model, f"epoch-{epoch_id + 1}.safetensors")


class ConditionalLoRATrainingModule(WanTrainingModule):
    def __init__(self, variant, adapter_rank=64, neutral_fraction=0.2, tau=1.0,
                 neutral_consistency_weight=0.0, scale_geometry_weight=0.0,
                 residual_norm_weight=0.0, attribute_to_context="none",
                 attribute_token_masking=False, attribute_context_dim=256,
                 attribute_context_heads=4, attribute_context_alpha=0.1,
                 v9_attribute_pooling=True,
                 v9_branch_combination="additive",
                 hierarchical_parity_variant="none", hierarchical_gate_init=0.01,
                 transferable_control_variant="none", transferable_router_dim=128,
                 transferable_router_temperature=1.0,
                 transferable_tau_min=0.2, transferable_tau_max=3.0,
                 transferable_even_power_min=0.5,
                 transferable_even_power_max=2.0,
                 transferable_even_power_init=1.0,
                 transferable_scale_anchor=3.0,
                 transferable_semantic_basis_count=8, transferable_semantic_topk=2,
                 transferable_semantic_basis_rank=None,
                 distillation_loss_variant="original",
                 distillation_alpha=1.0, distillation_beta=1.0,
                 distillation_gamma=1.0, distillation_eps=1e-6,
                 teacher_anchor_scale=3.0, direction_kappa=1.0,
                 **kwargs):
        super().__init__(**kwargs)
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
        self.variant, self.spec = variant, VARIANTS[variant]
        self.distillation_loss_variant = str(distillation_loss_variant).lower()
        if self.distillation_loss_variant not in SUPPORTED_DISTILLATION_LOSSES:
            raise ValueError(
                f"Unknown distillation loss {self.distillation_loss_variant!r}; "
                f"choose from {SUPPORTED_DISTILLATION_LOSSES}"
            )
        if variant in V10_VARIANTS:
            if self.distillation_loss_variant != "nccd":
                raise ValueError("V10 variants require distillation_loss_variant='nccd'")
        elif self.distillation_loss_variant == "nccd":
            raise ValueError("NCCD is supported only by V10 variants")
        elif (
            self.distillation_loss_variant != "original"
            and variant not in ("v9-1", "v9-2")
        ):
            raise ValueError(
                "Loss-V4/V5/V6/V7/V12/V13 are supported only by v9-1/v9-2"
            )
        self.distillation_alpha = float(distillation_alpha)
        self.distillation_beta = float(distillation_beta)
        self.distillation_gamma = float(distillation_gamma)
        self.distillation_eps = float(distillation_eps)
        self.teacher_anchor_scale = float(teacher_anchor_scale)
        self.direction_kappa = float(direction_kappa)
        if min(
            self.distillation_alpha, self.distillation_beta,
            self.distillation_gamma,
        ) < 0:
            raise ValueError("Distillation loss weights must be non-negative")
        if (
            self.distillation_eps <= 0
            or self.teacher_anchor_scale <= 0
            or self.direction_kappa <= 0
        ):
            raise ValueError(
                "distillation_eps, teacher_anchor_scale, and direction_kappa "
                "must be positive"
            )
        if hierarchical_parity_variant not in ("none", "v1", "v2", "v3", "v4"):
            raise ValueError("hierarchical_parity_variant must be one of: none, v1, v2, v3, v4")
        hierarchical_variants = (
            "t5_three_branch", "t5_attribute_three_branch", "v9-2",
        )
        if hierarchical_parity_variant != "none" and variant not in hierarchical_variants:
            raise ValueError(
                "Hierarchical parity is supported only by V6 "
                "(t5_three_branch), masked V7 (t5_attribute_three_branch), "
                "and V9-2"
            )
        if (
            hierarchical_parity_variant != "none"
            and variant == "t5_attribute_three_branch"
            and not attribute_token_masking
        ):
            raise ValueError(
                "Hierarchical V7 requires attribute_token_masking=True"
            )
        transferable_modes = ("none", "v_A1", "v_A1_Dual", "v_A2", "v_B1", "v_C1", "v_D1")
        if transferable_control_variant not in transferable_modes:
            raise ValueError(
                "transferable_control_variant must be one of: "
                + ", ".join(transferable_modes)
            )
        if transferable_control_variant != "none":
            transferable_variants = (
                "t5_three_branch", "t5_attribute_three_branch",
            )
            if variant not in transferable_variants:
                raise ValueError(
                    "Transferable control is supported only by V6 "
                    "(t5_three_branch) and masked V7 (t5_attribute_three_branch)"
                )
            if hierarchical_parity_variant != "none":
                raise ValueError(
                    "Transferable and hierarchical parity variants are mutually exclusive"
                )
            if variant == "t5_attribute_three_branch" and not attribute_token_masking:
                raise ValueError(
                    "Transferable V7 requires attribute_token_masking=True"
                )
        self.neutral_fraction = float(neutral_fraction)
        self.neutral_consistency_weight = float(neutral_consistency_weight)
        self.scale_geometry_weight = float(scale_geometry_weight)
        self.residual_norm_weight = float(residual_norm_weight)
        for name in (
            "neutral_consistency_weight", "scale_geometry_weight",
            "residual_norm_weight",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if variant in V10_VARIANTS:
            if not 0.0 < self.neutral_fraction < 1.0:
                raise ValueError(
                    "V10 neutral_fraction must be strictly between 0 and 1"
                )
            if self.pipe.scale_batch_size < 2:
                raise ValueError(
                    "V10 scale_batch_size must be at least 2 so a batch "
                    "contains both neutral and active scales"
                )
            if (
                self.neutral_consistency_weight > 0
                or self.scale_geometry_weight > 0
            ):
                raise ValueError(
                    "V10 replaces legacy neutral/geometry regularizers with "
                    "NCCD; keep their weights at zero"
                )

        self.attribute_token_masking = bool(attribute_token_masking)
        self.contextual_variant = self.spec.get("contextual", "none")
        self.v9_branch_combination = str(v9_branch_combination).lower()
        if self.v9_branch_combination not in ("additive", "multiplicative"):
            raise ValueError(
                "v9_branch_combination must be additive or multiplicative"
            )
        if self.v9_branch_combination != "additive" and variant != "v9-2":
            raise ValueError(
                "multiplicative V9 branch combination is supported only by v9-2"
            )
        self.v9_attribute_pooling = parse_bool_value(v9_attribute_pooling)
        if self.attribute_token_masking and not self.spec["attribute"]:
            raise ValueError(
                "attribute_token_masking requires an attribute-conditioned variant"
            )
        if self.contextual_variant != "none" and not self.attribute_token_masking:
            raise ValueError(
                "V9/V10 variants require attribute_token_masking=True"
            )
        if (
            self.contextual_variant in ("v10", "v10-2")
            and self.v9_attribute_pooling
        ):
            raise ValueError(
                "V10 requires V9_ATTRIBUTE_POOLING=0 for token-level attributes"
            )
        if self.contextual_variant == "none" and not self.v9_attribute_pooling:
            raise ValueError(
                "v9_attribute_pooling=0 is valid only for contextual variants"
            )
        self.conditioning = ConditioningState(
            attribute_token_masking=self.attribute_token_masking
        )

        # The original module's free delta is deliberately removed. These entrypoints
        # train only their own adapters and never modify the legacy training path.
        self.embedding_delta = None
        self.pipe.text_encoder.embedding_delta = None
        self.pipe.text_encoder.use_embedding_delta = False
        dim = self.pipe.text_encoder.dim
        self.attribute_to_context = str(attribute_to_context).lower()
        if self.attribute_to_context not in ("none", *AttributeContextFusion.MODES):
            raise ValueError("attribute_to_context must be one of: none, v1, v2")
        if self.attribute_to_context != "none" and not self.spec["attribute"]:
            raise ValueError(
                "Attribute-to-context fusion requires an attribute-conditioned variant"
            )
        if self.contextual_variant != "none" and self.attribute_to_context != "none":
            raise ValueError(
                "V9 has built-in context conditioning; set attribute_to_context=none"
            )
        self.attribute_context_fusion = None
        if self.attribute_to_context != "none":
            self.attribute_context_fusion = AttributeContextFusion(
                dim,
                self.attribute_to_context,
                hidden_dim=attribute_context_dim,
                num_heads=attribute_context_heads,
                alpha=attribute_context_alpha,
            )
        common = dict(
            rank=adapter_rank,
            three_branch=self.spec["branches"] == 3,
            attribute_conditioned=self.spec["attribute"],
            tau=tau,
        )
        if self.spec["location"] == "t5":
            self.output_adapter = T5OutputAdapter(
                dim,
                self.conditioning,
                product_mode=self.spec.get("product"),
                hierarchical_parity_variant=hierarchical_parity_variant,
                hierarchical_gate_init=hierarchical_gate_init,
                transferable_control_variant=transferable_control_variant,
                transferable_router_dim=transferable_router_dim,
                transferable_router_temperature=transferable_router_temperature,
                transferable_tau_min=transferable_tau_min,
                transferable_tau_max=transferable_tau_max,
                transferable_even_power_min=transferable_even_power_min,
                v9_branch_combination=self.v9_branch_combination,
                transferable_even_power_max=transferable_even_power_max,
                transferable_even_power_init=transferable_even_power_init,
                transferable_scale_anchor=transferable_scale_anchor,
                transferable_semantic_basis_count=transferable_semantic_basis_count,
                transferable_semantic_topk=transferable_semantic_topk,
                transferable_semantic_basis_rank=transferable_semantic_basis_rank,
                contextual_variant=self.contextual_variant,
                attribute_context_dim=attribute_context_dim,
                attribute_context_heads=attribute_context_heads,
                attribute_context_alpha=attribute_context_alpha,
                v9_attribute_pooling=self.v9_attribute_pooling,
                **common,
            )
        else:
            self.output_adapter = None
            install_cross_attention_adapters(
                self.pipe.dit,
                self.conditioning,
                condition_dim=dim if self.spec["attribute"] else None,
                **common,
            )

    def trainable_modules(self):
        return (p for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def encode_attribute(self, attribute):
        self.pipe.load_models_to_device(["text_encoder"])
        ids, mask = self.pipe.prompter.tokenizer(str(attribute), return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        context = self.pipe.text_encoder(ids, mask)
        return masked_mean_pool(context, mask)

    @torch.no_grad()
    def encode_attribute_tokens(self, attribute):
        self.pipe.load_models_to_device(["text_encoder"])
        ids, mask = self.pipe.prompter.tokenizer(
            str(attribute),
            return_mask=True,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        if not torch.all(mask.bool().any(dim=1)):
            raise ValueError("edit_attribute produced no valid T5 tokens")
        return self.pipe.text_encoder(ids, mask), mask

    @torch.no_grad()
    def encode_context(self, context_prompt):
        self.pipe.load_models_to_device(["text_encoder"])
        ids, mask = self.pipe.prompter.tokenizer(
            str(context_prompt), return_mask=True, add_special_tokens=True
        )
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        return self.pipe.text_encoder(ids, mask), mask

    @torch.no_grad()
    def encode_attribute_mask(self, prompt, attribute, require_match=True):
        prompt = self.pipe.prompter.process_prompt(
            str(prompt), positive=True
        )
        return build_attribute_token_mask(
            self.pipe.prompter.tokenizer,
            prompt,
            attribute,
            device=self.pipe.device,
            require_match=require_match,
        )

    @torch.no_grad()
    def encode_attribute_alignment(self, prompt, attribute, require_match=True):
        prompt = self.pipe.prompter.process_prompt(
            str(prompt), positive=True
        )
        return build_attribute_token_alignment(
            self.pipe.prompter.tokenizer,
            prompt,
            attribute,
            device=self.pipe.device,
            require_match=require_match,
        )

    @torch.no_grad()
    def encode_context_mask(self, prompt):
        prompt = self.pipe.prompter.process_prompt(str(prompt), positive=True)
        _, mask = self.pipe.prompter.tokenizer(
            prompt, return_mask=True, add_special_tokens=True
        )
        return mask.to(self.pipe.device)

    def _forward_preprocess_v10(self, data, target, positive, negative):
        positive_prompt = data.get("prompt_positive")
        if not positive_prompt:
            raise KeyError("V10 requires prompt_positive as its student carrier")

        raw_attributes = data.get("edit_attributes")
        if raw_attributes:
            attribute_specs = [dict(item) for item in raw_attributes]
        else:
            attribute = data.get("edit_attribite", data.get("edit_attribute"))
            negative_attribute = data.get("edit_attribute_negative")
            if not attribute or not negative_attribute:
                raise KeyError(
                    "V10 single-attribute samples require edit_attribute and "
                    "edit_attribute_negative"
                )
            attribute_specs = [{
                "name": str(attribute),
                "positive": str(attribute),
                "negative": str(negative_attribute),
            }]

        prompt_mask = self.encode_context_mask(positive_prompt).detach()
        prepared_attributes = []
        for index, spec in enumerate(attribute_specs, start=1):
            positive_text = spec.get("positive")
            negative_text = spec.get("negative")
            if not positive_text or not negative_text:
                raise KeyError(
                    f"V10 attribute {index} requires positive and negative text"
                )
            feature, feature_mask = self.encode_attribute_tokens(positive_text)
            alignment = self.encode_attribute_alignment(
                positive_prompt, positive_text, require_match=True
            )
            prepared_attributes.append({
                "name": str(spec.get("name", positive_text)),
                "positive": str(positive_text),
                "negative": str(negative_text),
                "feature": feature.detach(),
                "feature_mask": feature_mask.detach(),
                "alignment": alignment.detach(),
            })

        axis_contexts = []
        if len(prepared_attributes) > 1:
            teacher_fields = data.get("teacher_t1_additive")
            if not teacher_fields:
                raise KeyError(
                    "V10 multi-attribute samples require teacher_t1_additive"
                )
            teacher_fields = dict(teacher_fields)
            for index in range(1, len(prepared_attributes) + 1):
                positive_key = f"attribute_{index}_positive"
                negative_key = f"attribute_{index}_negative"
                if (
                    positive_key not in teacher_fields
                    or negative_key not in teacher_fields
                ):
                    raise KeyError(
                        "teacher_t1_additive is missing "
                        f"{positive_key!r} or {negative_key!r}"
                    )
                positive_axis_prompt = self.pipe.prompter.process_prompt(
                    str(teacher_fields[positive_key]), positive=True
                )
                negative_axis_prompt = self.pipe.prompter.process_prompt(
                    str(teacher_fields[negative_key]), positive=True
                )
                positive_axis, _ = self.encode_context(positive_axis_prompt)
                negative_axis, _ = self.encode_context(negative_axis_prompt)
                axis_contexts.append((
                    positive_axis.detach(), negative_axis.detach()
                ))

        target["v10_attributes"] = prepared_attributes
        target["v10_positive_prompt_mask"] = prompt_mask
        target["v10_axis_contexts"] = axis_contexts
        return target, positive, negative

    def forward_preprocess(self, data):
        target, positive, negative = super().forward_preprocess(data)
        if self.variant in V10_VARIANTS:
            return self._forward_preprocess_v10(
                data, target, positive, negative
            )
        attribute = data.get("edit_attribite", data.get("edit_attribute"))
        if self.spec["attribute"] and not attribute:
            raise KeyError("Attribute-conditioned variants require edit_attribite/edit_attribute in YAML")
        if self.spec["attribute"]:
            if self.contextual_variant != "none" and not self.v9_attribute_pooling:
                feature, feature_mask = self.encode_attribute_tokens(attribute)
            else:
                feature = self.encode_attribute(attribute)
                feature_mask = None
            target["edit_attribute_feature"] = feature.detach()
            target["edit_attribute_feature_mask"] = (
                feature_mask.detach() if feature_mask is not None else None
            )
        else:
            target["edit_attribute_feature"] = None
            target["edit_attribute_feature_mask"] = None
        if self.distillation_loss_variant == "loss-v6":
            reverse_attribute = data.get("edit_attribute_negative")
            if not reverse_attribute:
                raise KeyError(
                    "loss-v6 requires edit_attribute_negative in every YAML prompt"
                )
            if self.contextual_variant != "none" and not self.v9_attribute_pooling:
                reverse_feature, reverse_feature_mask = (
                    self.encode_attribute_tokens(reverse_attribute)
                )
                reverse_alignment = self.encode_attribute_alignment(
                    data["prompt_negative"],
                    reverse_attribute,
                    require_match=True,
                )
                reverse_token_mask = None
            else:
                reverse_feature = self.encode_attribute(reverse_attribute)
                reverse_feature_mask = None
                reverse_alignment = None
                reverse_token_mask = self.encode_attribute_mask(
                    data["prompt_negative"],
                    reverse_attribute,
                    require_match=True,
                )
            target["edit_reverse_attribute_feature"] = reverse_feature.detach()
            target["edit_reverse_attribute_feature_mask"] = (
                reverse_feature_mask.detach()
                if reverse_feature_mask is not None else None
            )
            target["edit_reverse_attribute_alignment"] = (
                reverse_alignment.detach() if reverse_alignment is not None else None
            )
            target["edit_reverse_attribute_mask"] = (
                reverse_token_mask.detach() if reverse_token_mask is not None else None
            )
        if self.attribute_token_masking:
            for key in ("prompt_positive", "prompt_negative"):
                if not data.get(key):
                    raise KeyError(
                        f"attribute_token_masking requires {key} in the dataset"
                    )
            if self.contextual_variant != "none" and not self.v9_attribute_pooling:
                target["edit_attribute_alignment_positive"] = (
                    self.encode_attribute_alignment(
                        data["prompt_positive"], attribute, require_match=True
                    ).detach()
                )
                target["edit_attribute_alignment_negative"] = (
                    self.encode_attribute_alignment(
                        data["prompt_negative"], attribute, require_match=False
                    ).detach()
                )
            else:
                target["edit_attribute_mask_positive"] = self.encode_attribute_mask(
                    data["prompt_positive"], attribute, require_match=True
                ).detach()
                target["edit_attribute_mask_negative"] = self.encode_attribute_mask(
                    data["prompt_negative"], attribute, require_match=False
                ).detach()
            self.conditioning.attribute_text = str(attribute)
        if (
            self.attribute_context_fusion is not None
            or self.contextual_variant != "none"
        ):
            context_prompt = data.get("prompt_target")
            if not context_prompt:
                raise KeyError(
                    "Context-conditioned variants require prompt_target as "
                    "de-attributed context"
                )
            context_feature, context_mask = self.encode_context(context_prompt)
            target["edit_context_feature"] = context_feature.detach()
            target["edit_context_mask"] = context_mask.detach()
        return target, positive, negative

    def _sample_neutral_mask(self, batch):
        """Sample each scale row independently at the requested neutral rate.

        This deliberately uses one Bernoulli draw per scale row instead of
        deriving a zero count from ``scale_batch_size``. Therefore changing
        ``scale_batch_size`` does not change the per-row probability of
        ``scale == 0``.
        """
        return torch.rand(batch, device=self.pipe.device) < self.neutral_fraction

    def _sample_lambdas(self, batch, neutral_mask=None):
        lo, hi = self.pipe.scale_min, self.pipe.scale_max
        magnitude = (hi - lo) * torch.rand(batch, device=self.pipe.device) + lo
        signs = torch.where(torch.rand_like(magnitude) < 0.5, -1.0, 1.0)
        values = magnitude * signs
        if neutral_mask is None:
            neutral_mask = self._sample_neutral_mask(batch)
        values[neutral_mask] = 0
        return values

    def _sample_v10_scale_sets(self, attribute_count, batch):
        """Sample neutral, every single axis, and a joint axis in one batch."""
        # Share the neutral mask across attributes so neutral rows are truly neutral.
        neutral_mask = self._sample_neutral_mask(batch)
        scale_sets = [
            self._sample_lambdas(batch, neutral_mask=neutral_mask)
            for _ in range(attribute_count)
        ]
        if attribute_count == 1:
            return scale_sets

        zero_count = int(neutral_mask.sum().item())
        
        minimum_batch = zero_count + attribute_count + 1
        if batch < minimum_batch:
            raise ValueError(
                "V10 multi-attribute NCCD requires scale_batch_size >= "
                f"{minimum_batch} for {zero_count} neutral, "
                f"{attribute_count} single-axis, and one joint sample; "
                f"got {batch}"
            )

        # Rows [zero_count, zero_count + K) isolate every attribute once.
        # The remaining rows retain nonzero scales on every attribute and
        # therefore supervise compositional responses.
        for axis in range(attribute_count):
            row = zero_count + axis
            for other_axis, scales in enumerate(scale_sets):
                if other_axis != axis:
                    scales[row] = 0
        return scale_sets

    @staticmethod
    def _flat_cosine(left, right, eps=1e-6):
        left = left.float().flatten(1)
        right = right.float().flatten(1)
        return torch.nn.functional.cosine_similarity(left, right, dim=1, eps=eps)

    def _scale_geometry_loss(self, outputs, branch_records, scales):
        # Geometry is defined relative to the learned neutral output at lambda=0,
        # so neutral drift cannot masquerade as an edit direction.
        edits = outputs.float() - outputs[2:3].float()
        neg_far, neg_near, _, pos_near, pos_far = edits
        cosine = (
            1.0 - self._flat_cosine(neg_far[None], neg_near[None]).mean()
            + 1.0 - self._flat_cosine(pos_near[None], pos_far[None]).mean()
        ) * 0.5

        rms = edits.flatten(1).square().mean(1).add(1e-8).sqrt()
        monotonic = (
            torch.relu(rms[1] - rms[0]) + torch.relu(rms[3] - rms[4])
        ) * 0.5

        far, near = scales[-1], scales[-2]
        neg_outer_slope = (outputs[1].float() - outputs[0].float()) / (far - near)
        neg_inner_slope = (outputs[2].float() - outputs[1].float()) / near
        pos_inner_slope = (outputs[3].float() - outputs[2].float()) / near
        pos_outer_slope = (outputs[4].float() - outputs[3].float()) / (far - near)
        smooth = 0.5 * (
            torch.nn.functional.mse_loss(neg_outer_slope, neg_inner_slope)
            + torch.nn.functional.mse_loss(pos_inner_slope, pos_outer_slope)
        )

        def orthogonal_fraction(vector, reference):
            vector, reference = vector.flatten(), reference.flatten()
            projection = (vector @ reference) / reference.square().sum().clamp_min(1e-6)
            orthogonal = vector - projection * reference
            return orthogonal.square().mean() / vector.square().mean().clamp_min(1e-6)

        non_edit = 0.5 * (
            orthogonal_fraction(neg_near, neg_far.detach())
            + orthogonal_fraction(pos_near, pos_far.detach())
        )

        # Directly decorrelate the direction and strength branch outputs.
        decorrelation_terms = []
        for components, _ in branch_records:
            if len(components) == 3:
                direction, strength = components[1], components[2]
                decorrelation_terms.append(
                    self._flat_cosine(direction, strength).abs().mean()
                )
        decorrelation = (
            torch.stack(decorrelation_terms).mean()
            if decorrelation_terms else outputs.new_zeros((), dtype=torch.float32)
        )
        return cosine + monotonic + smooth + non_edit + decorrelation

    @staticmethod
    def _branch_residual_norm_loss(records):
        terms = []
        for components, base_output in records:
            base_energy = base_output.detach().float().square().mean().clamp_min(1e-6)
            terms.extend(component.float().square().mean() / base_energy for component in components)
        if not terms:
            raise RuntimeError("Residual norm recording was enabled but no LoRA residual was captured")
        return torch.stack(terms).mean()

    def _forward_v10(self, target, positive, negative):
        attributes = target.pop("v10_attributes")
        prompt_mask = target.pop("v10_positive_prompt_mask")
        axis_contexts = target.pop("v10_axis_contexts")
        attribute_count = len(attributes)
        if attribute_count < 1:
            raise RuntimeError("V10 received an empty attribute set")
        if attribute_count > 1 and len(axis_contexts) != attribute_count:
            raise RuntimeError(
                "V10 multi-attribute teacher axes do not match the attributes"
            )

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
            target["input_latents"] = self.pipe.sample(inputs=target)
            x_t = self.pipe.scheduler.add_noise(
                target["input_latents"], target["noise"], timestep
            )
            for item in (target, positive, negative):
                item["latents"] = x_t

            self.conditioning.enabled = False
            self.conditioning.attribute_conditions.clear()
            v_base = self.pipe.model_fn(**target, timestep=timestep)
            if attribute_count == 1:
                v_pos = self.pipe.model_fn(**positive, timestep=timestep)
                v_neg = self.pipe.model_fn(**negative, timestep=timestep)
                directions = [
                    self.direction_kappa * (v_pos - v_neg)
                ]
            else:
                directions = []
                for positive_context, negative_context in axis_contexts:
                    axis_positive = dict(target)
                    axis_negative = dict(target)
                    axis_positive["context"] = positive_context
                    axis_negative["context"] = negative_context
                    v_pos = self.pipe.model_fn(
                        **axis_positive, timestep=timestep
                    )
                    v_neg = self.pipe.model_fn(
                        **axis_negative, timestep=timestep
                    )
                    directions.append(
                        self.direction_kappa * (v_pos - v_neg)
                    )

            scale_sets = self._sample_v10_scale_sets(
                attribute_count, self.pipe.scale_batch_size
            )
            teacher = v_base.expand(
                self.pipe.scale_batch_size, *v_base.shape[1:]
            ).float()
            scale_shape = (self.pipe.scale_batch_size,) + (1,) * (
                v_base.ndim - 1
            )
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
        if zero_mask.any():
            neutral_target = v_base.expand(
                int(zero_mask.sum()), *v_base.shape[1:]
            )
            neutral_loss = torch.nn.functional.mse_loss(
                predicted[zero_mask].float(), neutral_target.detach().float()
            )
        else:
            # Keep the Bernoulli neutral probability independent of batch size.
            # This minibatch simply contributes no L0 term.
            neutral_loss = predicted.new_zeros((), dtype=torch.float32)

        if attribute_count == 1:
            # As in the formulation, lambda=0 is supervised by both KD and L0.
            kd_loss = torch.nn.functional.mse_loss(
                predicted.float(), teacher.detach()
            )
            compositional_loss = predicted.new_zeros((), dtype=torch.float32)
        else:
            single_mask = active_count.eq(1)
            joint_mask = active_count.ge(2)
            if single_mask.any():
                kd_loss = torch.nn.functional.mse_loss(
                    predicted[single_mask].float(),
                    teacher[single_mask].detach().float()
                )
            elif joint_mask.any():
                kd_loss = torch.nn.functional.mse_loss(
                    predicted[joint_mask].float(),
                    teacher[joint_mask].detach().float()
                )
            else:
                kd_loss = predicted.new_zeros((), dtype=torch.float32)
            if joint_mask.any():
                compositional_loss = torch.nn.functional.mse_loss(
                    predicted[joint_mask].float(),
                    teacher[joint_mask].detach().float()
                )
            else:
                compositional_loss = predicted.new_zeros((), dtype=torch.float32)

        loss = kd_loss + self.distillation_alpha * neutral_loss
        loss = loss + self.distillation_beta * compositional_loss
        training_weight = self.pipe.scheduler.training_weight(timestep)
        loss = loss * training_weight

        if self.residual_norm_weight > 0:
            branch_ratio = self._branch_residual_norm_loss(
                self.conditioning.residual_records
            )
            loss = (
                loss
                + self.residual_norm_weight
                * branch_ratio
                * training_weight
            )
        return loss

    def forward(self, data, inputs=None):
        target, positive, negative = (
            self.forward_preprocess(data) if inputs is None else inputs
        )
        if self.variant in V10_VARIANTS:
            return self._forward_v10(target, positive, negative)
        feature = target.pop("edit_attribute_feature", None)
        feature_mask = target.pop("edit_attribute_feature_mask", None)
        context_feature = target.pop("edit_context_feature", None)
        context_mask = target.pop("edit_context_mask", None)
        positive_attribute_mask = target.pop("edit_attribute_mask_positive", None)
        negative_attribute_mask = target.pop("edit_attribute_mask_negative", None)
        positive_alignment = target.pop(
            "edit_attribute_alignment_positive", None
        )
        negative_alignment = target.pop(
            "edit_attribute_alignment_negative", None
        )
        reverse_feature = target.pop("edit_reverse_attribute_feature", None)
        reverse_feature_mask = target.pop(
            "edit_reverse_attribute_feature_mask", None
        )
        reverse_alignment = target.pop(
            "edit_reverse_attribute_alignment", None
        )
        reverse_token_mask = target.pop("edit_reverse_attribute_mask", None)
        token_level_v9 = (
            self.contextual_variant != "none"
            and not self.v9_attribute_pooling
        )
        if self.attribute_token_masking:
            if token_level_v9 and (
                feature_mask is None
                or positive_alignment is None
                or negative_alignment is None
            ):
                raise RuntimeError("Missing token-level V9 feature mask/alignment")
            if not token_level_v9 and (
                positive_attribute_mask is None or negative_attribute_mask is None
            ):
                raise RuntimeError("Missing positive/negative attribute token masks")
        if self.attribute_context_fusion is not None:
            if feature is None or context_feature is None or context_mask is None:
                raise RuntimeError("Missing attribute/context features for fusion")
            feature = self.attribute_context_fusion(
                feature, context_feature, context_mask
            )
        if self.contextual_variant != "none":
            if feature is None or context_feature is None or context_mask is None:
                raise RuntimeError("Missing V9 attribute/context features")
            self.conditioning.attribute_feature_mask = feature_mask
            self.conditioning.attribute_context_tokens = context_feature
            self.conditioning.attribute_context_mask = context_mask
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        with torch.no_grad():
            target.update(models); positive.update(models); negative.update(models)
            max_t = int(target.get("max_timestep_boundary", 1) * self.pipe.scheduler.num_train_timesteps)
            min_t = int(target.get("min_timestep_boundary", 0) * self.pipe.scheduler.num_train_timesteps)
            timestep = self.pipe.scheduler.timesteps[torch.randint(min_t, max_t, (1,))].to(
                dtype=self.pipe.torch_dtype, device=self.pipe.device
            )
            target["input_latents"] = self.pipe.sample(inputs=target)
            x_t = self.pipe.scheduler.add_noise(target["input_latents"], target["noise"], timestep)
            for item in (target, positive, negative): item["latents"] = x_t
            self.conditioning.enabled = False
            v_base = self.pipe.model_fn(**target, timestep=timestep)
            v_pos = self.pipe.model_fn(**positive, timestep=timestep)
            v_neg = self.pipe.model_fn(**negative, timestep=timestep)
            lambdas = self._sample_lambdas(self.pipe.scale_batch_size)
            if self.distillation_loss_variant == "loss-v5":
                teacher = parity_teacher(
                    v_base, v_pos, v_neg, lambdas, self.teacher_anchor_scale
                )
            else:
                teacher = linear_teacher(v_base, v_pos, v_neg, lambdas)

        contexts = [positive["context"].expand(self.pipe.scale_batch_size, -1, -1)]
        all_lambdas = [lambdas]
        attribute_masks = []
        attribute_alignments = []
        if self.attribute_token_masking:
            if token_level_v9:
                attribute_alignments = [
                    positive_alignment.expand(self.pipe.scale_batch_size, -1, -1)
                ]
            else:
                attribute_masks = [
                    positive_attribute_mask.expand(self.pipe.scale_batch_size, -1)
                ]
        def append_positive_scales(scales):
            start = sum(item.shape[0] for item in contexts)
            count = int(scales.shape[0])
            contexts.append(positive["context"].expand(count, -1, -1))
            all_lambdas.append(scales)
            if self.attribute_token_masking:
                if token_level_v9:
                    attribute_alignments.append(
                        positive_alignment.expand(count, -1, -1)
                    )
                else:
                    attribute_masks.append(
                        positive_attribute_mask.expand(count, -1)
                    )
            return slice(start, start + count)

        distillation_slices = {}
        if self.distillation_loss_variant == "loss-v4":
            magnitudes = lambdas.abs()
            distillation_slices["v4_neg"] = append_positive_scales(-magnitudes)
            distillation_slices["v4_zero"] = append_positive_scales(
                torch.zeros_like(magnitudes)
            )
            distillation_slices["v4_pos"] = append_positive_scales(magnitudes)
        elif self.distillation_loss_variant in (
            "loss-v7", "loss-v12", "loss-v12-kd", "loss-v13",
        ):
            distillation_slices["paired_zero"] = append_positive_scales(
                torch.zeros_like(lambdas)
            )
        elif self.distillation_loss_variant == "loss-v6":
            distillation_slices["positive_zero"] = append_positive_scales(
                lambdas.new_zeros(1)
            )

        neutral_index = None
        if self.neutral_consistency_weight > 0:
            neutral_index = sum(item.shape[0] for item in contexts)
            contexts.append(negative["context"])
            all_lambdas.append(lambdas.new_zeros(1))
            if self.attribute_token_masking:
                if token_level_v9:
                    attribute_alignments.append(negative_alignment)
                else:
                    attribute_masks.append(negative_attribute_mask)

        geometry_slice = None
        geometry_scales = None
        if self.scale_geometry_weight > 0:
            far = max(abs(float(self.pipe.scale_min)), abs(float(self.pipe.scale_max)))
            if far <= 0:
                raise ValueError("scale geometry loss requires a non-zero scale_range")
            near = max(min(abs(float(self.pipe.scale_min)), far), far * 0.5)
            if near >= far:
                near = far * 0.5
            geometry_scales = lambdas.new_tensor([-far, -near, 0.0, near, far])
            geometry_start = sum(item.shape[0] for item in contexts)
            geometry_slice = slice(geometry_start, geometry_start + 5)
            contexts.append(positive["context"].expand(5, -1, -1))
            all_lambdas.append(geometry_scales)
            if self.attribute_token_masking:
                if token_level_v9:
                    attribute_alignments.append(
                        positive_alignment.expand(5, -1, -1)
                    )
                else:
                    attribute_masks.append(
                        positive_attribute_mask.expand(5, -1)
                    )

        student = dict(positive)
        student["context"] = torch.cat(contexts, dim=0)
        combined_lambdas = torch.cat(all_lambdas, dim=0)
        student["latents"] = x_t.expand(combined_lambdas.shape[0], -1, -1, -1, -1)
        self.conditioning.lambdas = combined_lambdas
        self.conditioning.attribute_feature = feature
        self.conditioning.attribute_mask = (
            torch.cat(attribute_masks, dim=0)
            if self.attribute_token_masking and not token_level_v9 else None
        )
        self.conditioning.attribute_alignment = (
            torch.cat(attribute_alignments, dim=0)
            if token_level_v9 else None
        )
        self.conditioning.record_residuals = self.residual_norm_weight > 0 or self.scale_geometry_weight > 0
        self.conditioning.residual_records.clear()
        if self.output_adapter is not None:
            student["context"] = self.output_adapter(student["context"])
        self.conditioning.enabled = True
        all_predicted = self.pipe.model_fn(**student, timestep=timestep)
        predicted = all_predicted[:self.pipe.scale_batch_size]

        training_weight = self.pipe.scheduler.training_weight(timestep)
        kd_loss = torch.nn.functional.mse_loss(
            predicted.float(), teacher.float().detach()
        )
        teacher_direction = (v_pos - v_neg).detach()
        mode = self.distillation_loss_variant
        if mode in ("original", "loss-v5"):
            loss = kd_loss
        elif mode == "loss-v4":
            loss = loss_v4(
                all_predicted[distillation_slices["v4_neg"]],
                all_predicted[distillation_slices["v4_zero"]],
                all_predicted[distillation_slices["v4_pos"]],
                lambdas.abs(),
                teacher_direction,
                kd_loss,
                self.distillation_alpha,
                self.distillation_beta,
            )
        elif mode == "loss-v7":
            loss = loss_v7(
                predicted,
                all_predicted[distillation_slices["paired_zero"]],
                lambdas,
                teacher_direction,
                kd_loss,
                self.distillation_alpha,
            )
        elif mode in ("loss-v12", "loss-v12-kd"):
            loss = loss_v12(
                predicted,
                all_predicted[distillation_slices["paired_zero"]],
                lambdas,
                teacher_direction,
                v_base,
                self.distillation_alpha,
                self.distillation_beta,
                mode == "loss-v12-kd",
                kd_loss,
            )
        elif mode == "loss-v13":
            loss = loss_v13(
                predicted,
                all_predicted[distillation_slices["paired_zero"]],
                lambdas,
                teacher_direction,
                self.distillation_gamma,
                self.distillation_eps,
            )
        elif mode == "loss-v6":
            if reverse_feature is None:
                raise RuntimeError("loss-v6 reverse attribute feature is missing")
            reverse_source = reverse_feature
            if reverse_source.ndim == 2:
                reverse_source = reverse_source[:, None, :].expand(
                    -1, negative["context"].shape[1], -1
                )
            reverse_residual = self.output_adapter.adapter(
                reverse_source,
                lambdas.new_zeros(1),
                context_feature,
                context_mask,
                reverse_feature_mask,
            )
            if token_level_v9:
                if reverse_alignment is None:
                    raise RuntimeError("loss-v6 reverse alignment is missing")
                reverse_residual = torch.einsum(
                    "btk,bkd->btd",
                    reverse_alignment.to(
                        device=reverse_residual.device,
                        dtype=reverse_residual.dtype,
                    ),
                    reverse_residual,
                )
            else:
                if reverse_token_mask is None:
                    raise RuntimeError("loss-v6 reverse token mask is missing")
                reverse_residual = reverse_residual * reverse_token_mask.to(
                    device=reverse_residual.device,
                    dtype=reverse_residual.dtype,
                ).unsqueeze(-1)
            reverse_student = dict(negative)
            reverse_student["context"] = (
                negative["context"] + reverse_residual.to(negative["context"].dtype)
            )
            reverse_student["latents"] = x_t
            reverse_zero = self.pipe.model_fn(
                **reverse_student, timestep=timestep
            )
            positive_zero = all_predicted[
                distillation_slices["positive_zero"]
            ]
            loss = loss_v6(
                positive_zero,
                reverse_zero,
                kd_loss,
                self.distillation_alpha,
            )
        else:
            raise RuntimeError(f"Unhandled distillation loss mode: {mode}")
        loss = loss * training_weight

        if neutral_index is not None:
            positive_zero = predicted[lambdas == 0]
            neutral_outputs = torch.cat((positive_zero, all_predicted[neutral_index:neutral_index + 1]), dim=0)
            base = v_base.expand_as(neutral_outputs).detach().float()
            neutral_loss = torch.nn.functional.mse_loss(neutral_outputs.float(), base)
            neutral_loss = neutral_loss + torch.nn.functional.mse_loss(
                neutral_outputs[0].float(), neutral_outputs[-1].float()
            )
            loss = loss + self.neutral_consistency_weight * neutral_loss * training_weight

        if geometry_slice is not None:
            geometry_loss = self._scale_geometry_loss(
                all_predicted[geometry_slice], self.conditioning.residual_records, geometry_scales
            )
            loss = loss + self.scale_geometry_weight * geometry_loss * training_weight

        if self.residual_norm_weight > 0:
            final_residual = predicted.float() - v_pos.expand_as(predicted).detach().float()
            final_ratio = final_residual.square().mean() / (
                v_pos.detach().float().square().mean().clamp_min(1e-6)
            )
            branch_ratio = self._branch_residual_norm_loss(self.conditioning.residual_records)
            loss = loss + self.residual_norm_weight * (final_ratio + branch_ratio) * training_weight

        # Keep the state unchanged for activation-checkpoint recomputation. The
        # next call resets it before teacher inference.
        return loss



def main():
    parser = wan_parser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="v10-2")
    parser.add_argument("--adapter_rank", type=int, default=64)
    parser.add_argument("--neutral_fraction", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--hierarchical_parity_variant", choices=("none", "v1", "v2", "v3", "v4"), default="none")
    parser.add_argument("--transferable_control_variant", choices=("none", "v_A1", "v_A1_Dual", "v_A2", "v_B1", "v_C1", "v_D1"), default="none")
    parser.add_argument("--transferable_router_dim", type=int, default=128)
    parser.add_argument("--transferable_router_temperature", type=float, default=1.0)
    parser.add_argument("--transferable_tau_min", type=float, default=0.2)
    parser.add_argument("--transferable_tau_max", type=float, default=3.0)
    parser.add_argument("--transferable_even_power_min", type=float, default=0.5)
    parser.add_argument("--transferable_even_power_max", type=float, default=2.0)
    parser.add_argument("--transferable_even_power_init", type=float, default=1.0)
    parser.add_argument("--transferable_scale_anchor", type=float, default=3.0)
    parser.add_argument(
        "--v9_branch_combination",
        choices=("additive", "multiplicative"),
        default="additive",
    )
    parser.add_argument("--transferable_semantic_basis_count", type=int, default=8)
    parser.add_argument("--transferable_semantic_topk", type=int, default=2)
    parser.add_argument("--transferable_semantic_basis_rank", type=int, default=None)
    parser.add_argument("--hierarchical_gate_init", type=float, default=0.01)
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
    parser.add_argument("--embedding_delta_lr", type=float, default=1e-4)
    parser.add_argument("--scale_batch_size", type=int, default=4)
    parser.add_argument("--scale_range", type=float, nargs=2, default=(0.1, 5.0))
    parser.set_defaults(lora_base_model=None, lora_target_modules=None, lora_rank=None, trainable_models="")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.dataset_metadata_path)
    dataset = PromptCombinationDataset(cfg.prompts, cfg.prefixes)
    model = ConditionalLoRATrainingModule(
        variant=args.variant, adapter_rank=args.adapter_rank,
        neutral_fraction=args.neutral_fraction, tau=args.tau,
        hierarchical_parity_variant=args.hierarchical_parity_variant,
        transferable_control_variant=args.transferable_control_variant,
        transferable_router_dim=args.transferable_router_dim,
        transferable_router_temperature=args.transferable_router_temperature,
        transferable_tau_min=args.transferable_tau_min,
        v9_branch_combination=args.v9_branch_combination,
        transferable_tau_max=args.transferable_tau_max,
        transferable_even_power_min=args.transferable_even_power_min,
        transferable_even_power_max=args.transferable_even_power_max,
        transferable_even_power_init=args.transferable_even_power_init,
        transferable_scale_anchor=args.transferable_scale_anchor,
        transferable_semantic_basis_count=args.transferable_semantic_basis_count,
        transferable_semantic_topk=args.transferable_semantic_topk,
        transferable_semantic_basis_rank=args.transferable_semantic_basis_rank,
        hierarchical_gate_init=args.hierarchical_gate_init,
        attribute_to_context=args.attribute_to_context,
        attribute_token_masking=args.attribute_token_masking,
        attribute_context_dim=args.attribute_context_dim,
        attribute_context_heads=args.attribute_context_heads,
        attribute_context_alpha=args.attribute_context_alpha,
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
        model_paths=args.model_paths, model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models="", lora_base_model=None, lora_target_modules=None, lora_rank=None,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs, max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        scale_batch_size=args.scale_batch_size, scale_range=tuple(args.scale_range),
    )
    started = time.time()
    launch_training_task(dataset, model, VariantLogger(args.output_path), args=args)
    print(f"Training time: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
