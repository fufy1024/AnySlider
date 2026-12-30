"""Conditional low-rank adapters used by the attribute-edit variants."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
from torch import nn


@dataclass
class AttributeConditioningItem:
    """One independently scaled attribute used by parallel inference."""

    lambdas: torch.Tensor
    attribute_feature: torch.Tensor
    attribute_text: str
    attribute_feature_mask: torch.Tensor | None = None
    attribute_token_masking: bool = True
    attribute_mask: torch.Tensor | None = None
    attribute_alignment: torch.Tensor | None = None
    attribute_context_tokens: torch.Tensor | None = None
    attribute_context_mask: torch.Tensor | None = None


@dataclass
class ConditioningState:
    enabled: bool = False
    lambdas: torch.Tensor | None = None
    attribute_feature: torch.Tensor | None = None
    # Valid tokens in token-level E(a); distinct from the full-prompt mask.
    attribute_feature_mask: torch.Tensor | None = None
    attribute_token_masking: bool = False
    attribute_mask: torch.Tensor | None = None
    # [B,T,K] mapping from K attribute tokens back to T prompt tokens.
    attribute_alignment: torch.Tensor | None = None
    attribute_text: str | None = None
    attribute_context_tokens: torch.Tensor | None = None
    attribute_context_mask: torch.Tensor | None = None
    # Shared v1/v2 fusion module used only by opt-in inference paths.
    # Benchmark inference refreshes the fused condition when the concept changes.
    attribute_context_fusion: nn.Module | None = None
    # Retain adapter activations only when residual regularization is enabled.
    record_residuals: bool = False
    residual_records: list = field(default_factory=list)
    # Inference-only zero-shot composition. Every item is evaluated from the
    # same unmodified prompt context and the resulting residuals are summed.
    attribute_conditions: list[AttributeConditioningItem] = field(default_factory=list)


def _expand_batch(x: torch.Tensor, batch: int) -> torch.Tensor:
    if x.shape[0] == batch:
        return x
    if x.shape[0] == 1:
        return x.expand(batch, *x.shape[1:])
    raise ValueError(f"Cannot expand conditioning batch {x.shape[0]} to {batch}")

def parse_bool_value(value) -> bool:
    """Parse explicit boolean CLI/environment values without truthy-string bugs."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        f"Expected a boolean value (1/0, true/false, yes/no), got {value!r}"
    )


def remove_attribute_from_prompt(prompt: str, attribute: str) -> str:
    """Build fallback context when no explicit neutral prompt is available."""
    prompt, attribute = str(prompt).strip(), str(attribute).strip()
    if not prompt or not attribute:
        raise ValueError("Both prompt and attribute are required to build context")
    result, count = re.subn(
        re.escape(attribute), "", prompt, count=1, flags=re.IGNORECASE
    )
    if count == 0:
        raise ValueError(f"Attribute {attribute!r} is not present in prompt {prompt!r}")
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    result = re.sub(r"([,;:])\s*([,.;:!?])", r"\2", result)
    result = re.sub(r"\s{2,}", " ", result).strip(" ,;:")
    if not result:
        raise ValueError("Removing the attribute produced an empty context prompt")
    return result


def masked_mean_pool(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if tokens.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            f"Expected tokens [B,L,D] and mask [B,L], got {tokens.shape} and {mask.shape}"
        )
    weights = mask.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)


def build_attribute_token_mask(
    tokenizer,
    prompt: str,
    attribute: str,
    device=None,
    require_match: bool = True,
) -> torch.Tensor:
    """Match an attribute's complete token subsequence inside one prompt."""
    prompt, attribute = str(prompt).strip(), str(attribute).strip()
    if not prompt or not attribute:
        raise ValueError("prompt and attribute must both be non-empty")
    prompt_ids, attention_mask = tokenizer(
        prompt, return_mask=True, add_special_tokens=True
    )
    attribute_ids = tokenizer(
        attribute,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(
            f"Expected one tokenized prompt [1,L], got {prompt_ids.shape}"
        )
    if attribute_ids.ndim == 2:
        if attribute_ids.shape[0] != 1:
            raise ValueError(
                f"Expected one tokenized attribute [1,K], got {attribute_ids.shape}"
            )
        attribute_ids = attribute_ids[0]
    if attribute_ids.ndim != 1 or attribute_ids.numel() == 0:
        raise ValueError(
            f"Attribute {attribute!r} produced no usable tokenizer IDs"
        )

    prompt_ids = prompt_ids[0]
    valid = attention_mask[0].bool()
    length = int(attribute_ids.numel())
    token_mask = torch.zeros_like(prompt_ids, dtype=torch.bool)
    if prompt_ids.numel() >= length:
        windows = prompt_ids.unfold(0, length, 1)
        matches = windows.eq(attribute_ids.to(prompt_ids.device)).all(dim=1)
        for offset in range(length):
            token_mask[offset:offset + matches.numel()] |= matches
    token_mask &= valid
    if require_match and not token_mask.any():
        raise ValueError(
            f"Attribute {attribute!r} was not found as a complete token sequence "
            f"in prompt {prompt!r}"
        )
    if device is not None:
        token_mask = token_mask.to(device)
    return token_mask.unsqueeze(0)

def build_attribute_token_alignment(
    tokenizer,
    prompt: str,
    attribute: str,
    device=None,
    require_match: bool = True,
) -> torch.Tensor:
    """Align each token of E(a) with its matching full-prompt position.

    The returned boolean tensor has shape [1,T,K]. Every complete occurrence
    of the K-token attribute is represented, allowing a token-level attribute
    residual [B,K,D] to be mapped back into prompt space [B,T,D].
    """
    prompt, attribute = str(prompt).strip(), str(attribute).strip()
    if not prompt or not attribute:
        raise ValueError("prompt and attribute must both be non-empty")
    prompt_ids, attention_mask = tokenizer(
        prompt, return_mask=True, add_special_tokens=True
    )
    attribute_ids = tokenizer(
        attribute,
        add_special_tokens=False,
        padding=False,
        truncation=False,
    )
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
        raise ValueError(
            f"Expected one tokenized prompt [1,T], got {prompt_ids.shape}"
        )
    if attribute_ids.ndim == 2:
        if attribute_ids.shape[0] != 1:
            raise ValueError(
                f"Expected one tokenized attribute [1,K], got {attribute_ids.shape}"
            )
        attribute_ids = attribute_ids[0]
    if attribute_ids.ndim != 1 or attribute_ids.numel() == 0:
        raise ValueError(
            f"Attribute {attribute!r} produced no usable tokenizer IDs"
        )

    prompt_ids = prompt_ids[0]
    valid = attention_mask[0].bool()
    attribute_ids = attribute_ids.to(prompt_ids.device)
    token_count = int(attribute_ids.numel())
    alignment = torch.zeros(
        1, prompt_ids.numel(), token_count,
        dtype=torch.bool, device=prompt_ids.device,
    )
    if prompt_ids.numel() >= token_count:
        matches = prompt_ids.unfold(0, token_count, 1).eq(
            attribute_ids
        ).all(dim=1)
        for offset in range(token_count):
            alignment[0, offset:offset + matches.numel(), offset] |= matches
    alignment &= valid[None, :, None]
    if require_match and not alignment.any():
        raise ValueError(
            f"Attribute {attribute!r} was not found as a complete token sequence "
            f"in prompt {prompt!r}"
        )
    return alignment.to(device) if device is not None else alignment


def _apply_attribute_token_mask(
    tensor: torch.Tensor,
    state: ConditioningState,
) -> torch.Tensor:
    if not state.attribute_token_masking:
        return tensor
    if state.attribute_mask is None:
        raise RuntimeError(
            "Attribute token masking is enabled, but attribute_mask is missing"
        )
    if tensor.ndim != 3:
        raise ValueError(f"Expected residual [B,L,D], got {tensor.shape}")
    mask = _expand_batch(state.attribute_mask, tensor.shape[0])
    if mask.ndim != 2 or mask.shape[1] != tensor.shape[1]:
        raise ValueError(
            f"Attribute mask {mask.shape} does not match residual {tensor.shape}"
        )
    return tensor * mask.to(
        device=tensor.device, dtype=tensor.dtype
    ).unsqueeze(-1)


def _apply_attribute_token_alignment(
    tensor: torch.Tensor,
    state: ConditioningState,
    prompt_length: int,
) -> torch.Tensor:
    """Project [B,K,D] attribute residuals into [B,T,D] prompt space."""
    if state.attribute_alignment is None:
        raise RuntimeError(
            "Token-level V9 is enabled, but attribute_alignment is missing"
        )
    if tensor.ndim != 3:
        raise ValueError(f"Expected attribute residual [B,K,D], got {tensor.shape}")
    alignment = _expand_batch(state.attribute_alignment, tensor.shape[0])
    if (
        alignment.ndim != 3
        or alignment.shape[1] != prompt_length
        or alignment.shape[2] != tensor.shape[1]
    ):
        raise ValueError(
            f"Attribute alignment {alignment.shape} cannot map residual "
            f"{tensor.shape} to prompt length {prompt_length}"
        )
    return torch.einsum(
        "btk,bkd->btd",
        alignment.to(device=tensor.device, dtype=tensor.dtype),
        tensor,
    )


class AttributeContextFusion(nn.Module):
    """Fuse an attribute main path with a weaker de-attributed context path.

    v1: z = e_a + alpha * sigmoid(g([e_a;e_c])) * u([e_a;e_c])
    v2: z = e_a + alpha * W_o Attention(W_q e_a, W_k H_c, W_v H_c)
    """

    MODES = ("v1", "v2")

    def __init__(
        self,
        dim: int,
        mode: str,
        hidden_dim: int = 256,
        num_heads: int = 4,
        alpha: float = 0.1,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(
                f"Unknown attribute-to-context mode {mode!r}; choose from {self.MODES}"
            )
        if hidden_dim <= 0:
            raise ValueError("attribute_context_dim must be positive")
        if num_heads <= 0:
            raise ValueError("attribute_context_heads must be positive")
        if mode == "v2" and hidden_dim % num_heads != 0:
            raise ValueError(
                f"attribute_context_dim={hidden_dim} must be divisible by heads={num_heads}"
            )
        if alpha < 0:
            raise ValueError("attribute_context_alpha must be non-negative")
        self.dim = int(dim)
        self.mode = mode
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.alpha = float(alpha)

        if mode == "v1":
            self.joint = nn.Linear(2 * dim, hidden_dim)
            self.correction = nn.Linear(hidden_dim, dim)
            self.gate = nn.Linear(hidden_dim, dim)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
            nn.init.constant_(self.gate.bias, -2.0)
        else:
            self.query = nn.Linear(dim, hidden_dim)
            self.key = nn.Linear(dim, hidden_dim)
            self.value = nn.Linear(dim, hidden_dim)
            self.output = nn.Linear(hidden_dim, dim)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(
        self,
        attribute: torch.Tensor,
        context_tokens: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        if attribute.ndim != 2:
            raise ValueError(f"Expected attribute [B,D], got {attribute.shape}")
        context_tokens = _expand_batch(context_tokens, attribute.shape[0])
        context_mask = _expand_batch(context_mask, attribute.shape[0])
        if context_tokens.shape[-1] != self.dim or attribute.shape[-1] != self.dim:
            raise ValueError("Attribute/context feature dimensions do not match fusion dim")
        if not torch.all(context_mask.bool().any(dim=1)):
            raise ValueError("Each context must contain at least one valid token")

        original_dtype = attribute.dtype
        parameter_dtype = next(self.parameters()).dtype
        attribute_work = attribute.to(dtype=parameter_dtype)
        context_work = context_tokens.to(dtype=parameter_dtype)

        if self.mode == "v1":
            context_pooled = masked_mean_pool(context_work, context_mask)
            hidden = torch.nn.functional.silu(
                self.joint(torch.cat((attribute_work, context_pooled), dim=-1))
            )
            correction = self.correction(hidden)
            gate = torch.sigmoid(self.gate(hidden))
            fused = attribute_work + self.alpha * gate * correction
        else:
            batch, length = context_work.shape[:2]
            head_dim = self.hidden_dim // self.num_heads
            query = self.query(attribute_work).view(
                batch, self.num_heads, 1, head_dim
            )
            key = self.key(context_work).view(
                batch, length, self.num_heads, head_dim
            ).transpose(1, 2)
            value = self.value(context_work).view(
                batch, length, self.num_heads, head_dim
            ).transpose(1, 2)
            scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)
            valid = context_mask.to(
                device=scores.device, dtype=torch.bool
            )[:, None, None, :]
            attention = torch.softmax(scores.masked_fill(~valid, -torch.inf), dim=-1)
            attended = torch.matmul(attention, value).transpose(1, 2).reshape(
                batch, self.hidden_dim
            )
            fused = attribute_work + self.alpha * self.output(attended)
        return fused.to(dtype=original_dtype)


class LowRankBranch(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        up_init_std: float | None = None,
    ):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(in_dim))
        if up_init_std is None:
            nn.init.zeros_(self.up.weight)
        else:
            nn.init.normal_(self.up.weight, std=float(up_init_std))

    def forward(self, x):
        # Accelerate/model placement can keep these trainable projections in
        # fp32 or cast them to bf16.  Match each Linear's parameter dtype
        # instead of unconditionally promoting the activation to fp32.
        original_dtype = x.dtype
        hidden = self.down(x.to(dtype=self.down.weight.dtype))
        hidden = torch.nn.functional.silu(hidden)
        hidden = hidden.to(dtype=self.up.weight.dtype)
        return self.up(hidden).to(dtype=original_dtype)


class ScalarStrengthBranch(nn.Module):
    """Map one globally pooled prompt feature to a positive scalar strength."""

    def __init__(self, in_dim: int, rank: int, initial_strength: float = 0.01):
        super().__init__()
        if initial_strength <= 0:
            raise ValueError("initial_strength must be positive")
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, 1, bias=True)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(in_dim))
        nn.init.zeros_(self.up.weight)
        # softplus(inverse_softplus(x)) == x. Starting from a small positive
        # strength keeps the normalized-direction variant close to the frozen
        # base while retaining gradients through both factors.
        nn.init.constant_(self.up.bias, math.log(math.expm1(initial_strength)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_dtype = x.dtype
        hidden = self.down(x.to(dtype=self.down.weight.dtype))
        hidden = torch.nn.functional.silu(hidden)
        logits = self.up(hidden.to(dtype=self.up.weight.dtype))
        return torch.nn.functional.softplus(logits).to(dtype=original_dtype)


class ProductAdapter(nn.Module):
    """Neutral residual plus signed scale * scalar strength * direction.

    raw implements v8-1:        N + lambda * rho * D
    normalized implements v8-2: N + lambda * rho * RMSNorm(D)

    The neutral and direction branches retain v6's token-wise full-prompt
    mapping. Only the scalar strength branch pools the complete, zero-padded
    T5 prompt, so it cannot introduce a second feature-space direction.
    """

    MODES = ("raw", "normalized")

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int = 64,
        mode: str = "raw",
        eps: float = 1e-6,
        initial_strength: float = 0.01,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(
                f"Unknown product adapter mode {mode!r}; choose from {self.MODES}"
            )
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.mode = mode
        self.eps = float(eps)
        self.neutral = LowRankBranch(in_dim, out_dim, rank)
        # Unlike the additive adapters, v8-2 needs a defined direction before
        # normalization. A random LoRA-style up projection plus a 0.01 scalar
        # strength gives a small initial edit without the zero-vector singularity.
        self.direction = LowRankBranch(
            in_dim, out_dim, rank, up_init_std=1.0 / math.sqrt(rank)
        )
        self.strength = ScalarStrengthBranch(
            in_dim, rank, initial_strength=initial_strength
        )

    @staticmethod
    def _pool_prompt(source: torch.Tensor) -> torch.Tensor:
        if source.ndim == 2:
            return source
        if source.ndim != 3:
            raise ValueError(f"Expected source [B,D] or [B,L,D], got {source.shape}")
        # WanPrompter explicitly zeros padded T5 positions. Recover the valid
        # token mask here so the scalar does not depend on the padding length.
        mask = source.detach().abs().sum(dim=-1).ne(0)
        if not torch.all(mask.any(dim=1)):
            raise ValueError("Each prompt must contain at least one non-padding token")
        return masked_mean_pool(source, mask)

    def forward(
        self,
        source: torch.Tensor,
        lambdas: torch.Tensor,
        return_components: bool = False,
    ):
        lambdas = lambdas.to(source.device, torch.float32)
        shape = (lambdas.shape[0],) + (1,) * (source.ndim - 1)
        neutral = self.neutral(source)
        direction = self.direction(source)
        if self.mode == "normalized":
            # Normalize each contextualized token direction across its hidden
            # dimension. Zero padding remains exactly zero.
            direction_rms = direction.float().square().mean(
                dim=-1, keepdim=True
            ).add(self.eps).sqrt()
            direction = direction / direction_rms.to(dtype=direction.dtype)
        strength = self.strength(self._pool_prompt(source))
        strength_shape = (strength.shape[0],) + (1,) * (source.ndim - 1)
        edit = (
            lambdas.reshape(shape).to(dtype=source.dtype)
            * strength.reshape(strength_shape).to(dtype=source.dtype)
            * direction
        )
        output = neutral + edit
        components = (neutral, edit)
        if return_components:
            return output.to(dtype=source.dtype), components
        return output.to(dtype=source.dtype)


class BranchedAdapter(nn.Module):
    """Two branches (neutral/direction) or three (+strength)."""

    def __init__(self, in_dim, out_dim, rank=64, three_branch=False, tau=1.0, eps=1e-6):
        super().__init__()
        self.neutral = LowRankBranch(in_dim, out_dim, rank)
        self.direction = LowRankBranch(in_dim, out_dim, rank)
        self.strength = LowRankBranch(in_dim, out_dim, rank) if three_branch else None
        self.tau, self.eps = float(tau), float(eps)

    def forward(self, source: torch.Tensor, lambdas: torch.Tensor, return_components=False):
        lambdas = lambdas.to(source.device, torch.float32)
        shape = (lambdas.shape[0],) + (1,) * (source.ndim - 1)
        if self.strength is None:
            direction_scale = lambdas.reshape(shape)
            neutral = self.neutral(source)
            direction = direction_scale * self.direction(source)
            output = neutral + direction
            components = (neutral, direction)
            if return_components:
                return output.to(dtype=source.dtype), components
            return output.to(dtype=source.dtype)
        odd = torch.tanh(lambdas / self.tau).reshape(shape)
        even = (torch.sqrt(lambdas.square() + self.eps) - math.sqrt(self.eps)).reshape(shape)
        neutral = self.neutral(source)
        direction = odd * self.direction(source)
        strength = even * self.strength(source)
        output = neutral + direction + strength
        components = (neutral, direction, strength)
        if return_components:
            return output.to(dtype=source.dtype), components
        return output.to(dtype=source.dtype)



def _pool_non_padding_tokens(source: torch.Tensor) -> torch.Tensor:
    """Pool a global routing condition from attribute or prompt features."""
    if source.ndim == 2:
        return source
    if source.ndim != 3:
        raise ValueError(f"Expected source [B,D] or [B,L,D], got {source.shape}")
    # Wan's prompt encoder explicitly zeros padded positions. V7 repeats E(a)
    # over L, whereas V6 supplies the token-wise prompt representation; this
    # pooling therefore gives one common router interface for both variants.
    mask = source.detach().abs().sum(dim=-1).ne(0)
    if not torch.all(mask.any(dim=1)):
        raise ValueError("Each routing condition must contain a non-zero token")
    return masked_mean_pool(source, mask)


class _AttributeRouter(nn.Module):
    """Small shared network that maps text semantics to mixture weights."""

    def __init__(
        self,
        dim: int,
        outputs: int,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        initial_index: int | None = None,
        sparse_topk: int | None = None,
    ):
        super().__init__()
        if outputs < 1 or hidden_dim < 1:
            raise ValueError("Router dimensions must be positive")
        if temperature <= 0:
            raise ValueError("router_temperature must be positive")
        if sparse_topk is not None and not 1 <= sparse_topk <= outputs:
            raise ValueError(
                f"semantic_topk must be in [1, {outputs}], got {sparse_topk}"
            )
        self.temperature = float(temperature)
        self.sparse_topk = sparse_topk
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, hidden_dim)
        self.up = nn.Linear(hidden_dim, outputs)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        if initial_index is not None:
            if not 0 <= initial_index < outputs:
                raise ValueError("initial_index is outside the router output range")
            # Start A2/D1 at the original V7 tanh/sqrt response while retaining
            # non-zero softmax gradients for the other shared scale bases.
            with torch.no_grad():
                self.up.bias.fill_(-3.0)
                self.up.bias[initial_index] = 3.0

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        parameter_dtype = self.down.weight.dtype
        condition = condition.to(dtype=parameter_dtype)
        hidden = torch.nn.functional.silu(self.down(self.norm(condition)))
        logits = self.up(hidden.to(dtype=self.up.weight.dtype)) / self.temperature
        if self.sparse_topk is not None and self.sparse_topk < logits.shape[-1]:
            values, indices = logits.topk(self.sparse_topk, dim=-1)
            weights = torch.softmax(values, dim=-1)
            routed = torch.zeros_like(logits)
            return routed.scatter(-1, indices, weights)
        return torch.softmax(logits, dim=-1)


class TransferableParityAdapter(nn.Module):
    """A1--D1 shared controllers for transferable continuous attributes.

    A1: attribute-adaptive odd temperature.
    A1-Dual: adaptive odd temperature plus adaptive even curvature.
    A2: attribute-routed mixture of three shared odd/even scale bases.
    B1: dense routing over shared semantic direction/strength bases.
    C1: Top-k sparse routing over the shared semantic bases.
    D1: A2 shared scale bases plus C1 sparse shared semantic bases.

    The adapter consumes E(a) for masked V7 and a pooled full-prompt feature
    for V6. All learned networks are shared across attributes; no attribute ID
    table is used, so the same routing functions can process unseen text.
    """

    MODES = ("v_A1", "v_A1_Dual", "v_A2", "v_B1", "v_C1", "v_D1")
    _SEMANTIC_MODES = ("v_B1", "v_C1", "v_D1")
    _SHARED_SCALE_MODES = ("v_A2", "v_D1")

    def __init__(
        self,
        dim: int,
        rank: int = 64,
        mode: str = "v_A1",
        tau: float = 1.0,
        eps: float = 1e-6,
        router_dim: int = 128,
        router_temperature: float = 1.0,
        tau_min: float = 0.2,
        tau_max: float = 3.0,
        even_power_min: float = 0.5,
        even_power_max: float = 2.0,
        even_power_init: float = 1.0,
        scale_anchor: float = 3.0,
        semantic_basis_count: int = 8,
        semantic_topk: int = 2,
        semantic_basis_rank: int | None = None,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown transferable control mode {mode!r}")
        if not 0 < tau_min < tau_max:
            raise ValueError("Require 0 < tau_min < tau_max")
        if not tau_min < tau < tau_max:
            raise ValueError(
                f"tau={tau} must be strictly between tau_min={tau_min} "
                f"and tau_max={tau_max}"
            )
        if not 0 < even_power_min < even_power_init < even_power_max:
            raise ValueError(
                "Require 0 < even_power_min < even_power_init < even_power_max"
            )
        if eps <= 0 or scale_anchor <= 0:
            raise ValueError("eps and scale_anchor must be positive")
        if semantic_basis_count < 1:
            raise ValueError("semantic_basis_count must be positive")
        if not 1 <= semantic_topk <= semantic_basis_count:
            raise ValueError("semantic_topk must be in [1, semantic_basis_count]")

        self.mode = mode
        self.tau = float(tau)
        self.eps = float(eps)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.even_power_min = float(even_power_min)
        self.even_power_max = float(even_power_max)
        self.even_power_init = float(even_power_init)
        self.scale_anchor = float(scale_anchor)
        self.semantic_basis_count = int(semantic_basis_count)
        self.semantic_topk = int(semantic_topk)
        self.neutral = LowRankBranch(dim, dim, rank)

        if mode in self._SEMANTIC_MODES:
            basis_rank = (
                max(1, rank // semantic_basis_count)
                if semantic_basis_rank is None
                else int(semantic_basis_rank)
            )
            if basis_rank < 1:
                raise ValueError("semantic_basis_rank must be positive")
            self.semantic_basis_rank = basis_rank
            self.direction_bases = nn.ModuleList(
                LowRankBranch(dim, dim, basis_rank)
                for _ in range(semantic_basis_count)
            )
            self.strength_bases = nn.ModuleList(
                LowRankBranch(dim, dim, basis_rank)
                for _ in range(semantic_basis_count)
            )
            sparse_topk = semantic_topk if mode in ("v_C1", "v_D1") else None
            self.direction_router = _AttributeRouter(
                dim, semantic_basis_count, router_dim,
                router_temperature, sparse_topk=sparse_topk,
            )
            self.strength_router = _AttributeRouter(
                dim, semantic_basis_count, router_dim,
                router_temperature, sparse_topk=sparse_topk,
            )
            # Break the initial Top-k tie with a tiny semantic projection so
            # different attributes can select different bases from step one.
            nn.init.normal_(self.direction_router.up.weight, std=1e-3)
            nn.init.normal_(self.strength_router.up.weight, std=1e-3)
        else:
            self.semantic_basis_rank = None
            self.direction = LowRankBranch(dim, dim, rank)
            self.strength = LowRankBranch(dim, dim, rank)

        if mode in ("v_A1", "v_A1_Dual"):
            self.tau_router = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, router_dim),
                nn.SiLU(),
                nn.Linear(router_dim, 1),
            )
            final = self.tau_router[-1]
            nn.init.zeros_(final.weight)
            tau_ratio = (tau - tau_min) / (tau_max - tau_min)
            nn.init.constant_(final.bias, math.log(tau_ratio / (1.0 - tau_ratio)))
            if mode == "v_A1_Dual":
                self.even_power_router = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, router_dim),
                    nn.SiLU(),
                    nn.Linear(router_dim, 1),
                )
                power_final = self.even_power_router[-1]
                nn.init.zeros_(power_final.weight)
                power_ratio = (
                    (even_power_init - even_power_min)
                    / (even_power_max - even_power_min)
                )
                nn.init.constant_(
                    power_final.bias,
                    math.log(power_ratio / (1.0 - power_ratio)),
                )
        elif mode in self._SHARED_SCALE_MODES:
            # Index 1 is exactly the original normalized tanh/sqrt curve.
            self.odd_scale_router = _AttributeRouter(
                dim, 3, router_dim, router_temperature, initial_index=1
            )
            self.even_scale_router = _AttributeRouter(
                dim, 3, router_dim, router_temperature, initial_index=1
            )

    @staticmethod
    def _mix_bases(
        bases: nn.ModuleList,
        source: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        stacked = torch.stack([basis(source) for basis in bases], dim=1)
        shape = (weights.shape[0], weights.shape[1]) + (1,) * (source.ndim - 1)
        return (stacked * weights.reshape(shape).to(stacked.dtype)).sum(dim=1)

    def _semantic_residuals(
        self,
        source: torch.Tensor,
        condition: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode not in self._SEMANTIC_MODES:
            return self.direction(source), self.strength(source)
        direction_weights = self.direction_router(condition)
        strength_weights = self.strength_router(condition)
        return (
            self._mix_bases(self.direction_bases, source, direction_weights),
            self._mix_bases(self.strength_bases, source, strength_weights),
        )

    def _fixed_scales(self, lambdas: torch.Tensor):
        odd = torch.tanh(lambdas / self.tau)
        even = torch.sqrt(lambdas.square() + self.eps) - math.sqrt(self.eps)
        return odd, even

    def _adaptive_tau_scales(
        self,
        condition: torch.Tensor,
        lambdas: torch.Tensor,
        adaptive_even: bool = False,
    ):
        tau_router_dtype = next(self.tau_router.parameters()).dtype
        logits = self.tau_router(
            condition.to(dtype=tau_router_dtype)
        ).squeeze(-1).float()
        adaptive_tau = self.tau_min + (
            self.tau_max - self.tau_min
        ) * torch.sigmoid(logits.float())
        anchor_amplitude = math.tanh(self.scale_anchor / self.tau)
        denominator = torch.tanh(self.scale_anchor / adaptive_tau).clamp_min(self.eps)
        odd = anchor_amplitude * torch.tanh(lambdas / adaptive_tau) / denominator
        base_even = torch.sqrt(lambdas.square() + self.eps) - math.sqrt(self.eps)
        if not adaptive_even:
            return odd, base_even

        even_power_router_dtype = next(
            self.even_power_router.parameters()
        ).dtype
        power_logits = self.even_power_router(
            condition.to(dtype=even_power_router_dtype)
        ).squeeze(-1).float()
        adaptive_power = self.even_power_min + (
            self.even_power_max - self.even_power_min
        ) * torch.sigmoid(power_logits.float())
        even_anchor = math.sqrt(
            self.scale_anchor * self.scale_anchor + self.eps
        ) - math.sqrt(self.eps)
        normalized = base_even / even_anchor
        # log(clamp(.)) keeps the exponent gradient finite at lambda=0;
        # where() then restores the exact zero required by neutral editing.
        powered = torch.where(
            normalized > 0,
            torch.exp(
                adaptive_power
                * torch.log(normalized.clamp_min(self.eps))
            ),
            torch.zeros_like(normalized),
        )
        return odd, even_anchor * powered

    def _shared_basis_scales(self, condition: torch.Tensor, lambdas: torch.Tensor):
        anchor = self.scale_anchor
        odd_bases = torch.stack((
            lambdas / anchor,
            torch.tanh(lambdas / self.tau) / math.tanh(anchor / self.tau),
            torch.sign(lambdas) * torch.log1p(lambdas.abs()) / math.log1p(anchor),
        ), dim=-1)
        sqrt_zero = math.sqrt(self.eps)
        sqrt_anchor = math.sqrt(anchor * anchor + self.eps) - sqrt_zero
        exp_denominator = 1.0 - math.exp(-1.0)
        even_bases = torch.stack((
            (lambdas / anchor).square(),
            (torch.sqrt(lambdas.square() + self.eps) - sqrt_zero) / sqrt_anchor,
            (1.0 - torch.exp(-lambdas.square() / (anchor * anchor))) / exp_denominator,
        ), dim=-1)
        odd_weights = self.odd_scale_router(condition).to(odd_bases.dtype)
        even_weights = self.even_scale_router(condition).to(even_bases.dtype)
        return (
            math.tanh(anchor / self.tau) * (odd_bases * odd_weights).sum(dim=-1),
            sqrt_anchor * (even_bases * even_weights).sum(dim=-1),
        )

    def forward(self, source, lambdas, return_components=False):
        if source.ndim not in (2, 3):
            raise ValueError(f"Expected source [B,D] or [B,L,D], got {source.shape}")
        lambdas = lambdas.to(source.device, torch.float32)
        if lambdas.ndim != 1 or lambdas.shape[0] != source.shape[0]:
            raise ValueError("Expected one lambda per source batch item")
        condition = _pool_non_padding_tokens(source)
        neutral = self.neutral(source)
        direction_residual, strength_residual = self._semantic_residuals(
            source, condition
        )
        if self.mode in ("v_A1", "v_A1_Dual"):
            odd, even = self._adaptive_tau_scales(
                condition,
                lambdas,
                adaptive_even=self.mode == "v_A1_Dual",
            )
        elif self.mode in self._SHARED_SCALE_MODES:
            odd, even = self._shared_basis_scales(condition, lambdas)
        else:
            odd, even = self._fixed_scales(lambdas)
        shape = (lambdas.shape[0],) + (1,) * (source.ndim - 1)
        direction = odd.reshape(shape).to(source.dtype) * direction_residual
        strength = even.reshape(shape).to(source.dtype) * strength_residual
        output = neutral + direction + strength
        components = (neutral, direction, strength)
        if return_components:
            return output.to(source.dtype), components
        return output.to(source.dtype)


class V9ContextualParityAdapter(nn.Module):
    """Context-grounded V7 adapters with parallel neutral/odd/even heads.

    v9-1: gated pooled-context residual fusion before the three heads.
    v9-2: attribute-query token-level context attention before the heads.
    v9-3: attribute-only heads followed by branch-specific context FiLM.

    The attribute is always the main path. Context corrections are scaled by
    alpha and all context-output projections are zero initialized, so each
    mode starts exactly from the original attribute-conditioned V7 behavior.
    """

    MODES = ("v9-1", "v9-2", "v9-3")
    BRANCH_COMBINATIONS = ("additive", "multiplicative")

    def __init__(
        self,
        dim: int,
        rank: int = 64,
        mode: str = "v9-1",
        hidden_dim: int = 256,
        num_heads: int = 4,
        alpha: float = 0.1,
        branch_combination: str = "additive",
        hierarchical_variant: str = "none",
        hierarchical_gate_init: float = 0.01,
        attribute_pooling: bool = True,
        tau: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown V9 contextual mode {mode!r}")
        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("V9 context dimensions and heads must be positive")
        if mode == "v9-2" and hidden_dim % num_heads != 0:
            raise ValueError(
                f"attribute_context_dim={hidden_dim} must be divisible by "
                f"attribute_context_heads={num_heads}"
            )
        if alpha < 0:
            raise ValueError("attribute_context_alpha must be non-negative")
        branch_combination = str(branch_combination).lower()
        if branch_combination not in self.BRANCH_COMBINATIONS:
            raise ValueError(
                "Unknown V9 branch combination "
                f"{branch_combination!r}; choose from {self.BRANCH_COMBINATIONS}"
            )
        if branch_combination != "additive" and mode != "v9-2":
            raise ValueError(
                "Multiplicative V9 branch combination is supported only by v9-2"
            )
        if hierarchical_variant not in ("none", "v1", "v2", "v3", "v4"):
            raise ValueError(
                "hierarchical_variant must be one of: none, v1, v2, v3, v4"
            )
        if hierarchical_variant != "none" and mode != "v9-2":
            raise ValueError(
                "Hierarchical V9 parity is supported only by v9-2"
            )
        if not 0.0 < hierarchical_gate_init < 1.0:
            raise ValueError(
                "hierarchical_gate_init must be between 0 and 1"
            )
        self.mode = mode
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.alpha = float(alpha)
        self.attribute_pooling = parse_bool_value(attribute_pooling)
        self.tau = float(tau)
        self.branch_combination = branch_combination
        self.hierarchical_variant = hierarchical_variant
        self.eps = float(eps)

        self.neutral = LowRankBranch(dim, dim, rank)
        direction_multiplier = (
            1 if hierarchical_variant in ("none", "v1", "v4") else 2
        )
        strength_multiplier = {
            "none": 1, "v1": 2, "v2": 3, "v3": 3, "v4": 1,
        }[hierarchical_variant]
        self.direction = LowRankBranch(direction_multiplier * dim, dim, rank)
        self.strength = LowRankBranch(strength_multiplier * dim, dim, rank)
        if hierarchical_variant == "v4":
            gate_logit = math.log(
                hierarchical_gate_init / (1.0 - hierarchical_gate_init)
            )
            self.odd_gate_logit = nn.Parameter(torch.tensor(gate_logit))
        else:
            self.register_parameter("odd_gate_logit", None)

        if mode == "v9-1":
            self.context_joint = nn.Linear(2 * dim, hidden_dim)
            self.context_correction = nn.Linear(hidden_dim, dim)
            self.context_gate = nn.Linear(2 * dim, dim)
            nn.init.zeros_(self.context_correction.weight)
            nn.init.zeros_(self.context_correction.bias)
            nn.init.zeros_(self.context_gate.weight)
            nn.init.constant_(self.context_gate.bias, -2.0)
        elif mode == "v9-2":
            self.context_query = nn.Linear(dim, hidden_dim)
            self.context_key = nn.Linear(dim, hidden_dim)
            self.context_value = nn.Linear(dim, hidden_dim)
            self.context_output = nn.Linear(hidden_dim, dim)
            self.context_gate = nn.Linear(dim + hidden_dim, dim)
            nn.init.zeros_(self.context_output.weight)
            nn.init.zeros_(self.context_output.bias)
            nn.init.zeros_(self.context_gate.weight)
            nn.init.constant_(self.context_gate.bias, -2.0)
        else:
            self.film_joint = nn.Linear(2 * dim, hidden_dim)
            self.film_output = nn.Linear(hidden_dim, 3 * dim)
            nn.init.zeros_(self.film_output.weight)
            nn.init.zeros_(self.film_output.bias)

    def _prepare_conditions(
        self,
        source: torch.Tensor,
        context_tokens: torch.Tensor,
        context_mask: torch.Tensor,
        attribute_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if source.ndim != 3:
            raise ValueError(f"Expected V9 source [B,L,D], got {source.shape}")
        if context_tokens.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                "Expected V9 context tokens [B,Lc,D] and mask [B,Lc], got "
                f"{context_tokens.shape} and {context_mask.shape}"
            )
        batch = source.shape[0]
        context_tokens = _expand_batch(context_tokens, batch)
        context_mask = _expand_batch(context_mask, batch)
        if context_tokens.shape[:2] != context_mask.shape:
            raise ValueError("V9 context token and mask shapes do not match")
        if context_tokens.shape[-1] != self.dim or source.shape[-1] != self.dim:
            raise ValueError("V9 attribute/context feature dimensions do not match")
        if not torch.all(context_mask.bool().any(dim=1)):
            raise ValueError("Each V9 context must contain at least one valid token")
        if self.attribute_pooling:
            # Pooled V9 receives E(a) broadcast over the prompt length. Reuse
            # one copy to preserve exact BF16 equivalence with the original V7.
            attribute = source[:, 0, :]
            attribute_mask = None
        else:
            if attribute_mask is None:
                raise RuntimeError(
                    "Non-pooled V9 requires attribute_feature_mask"
                )
            attribute_mask = _expand_batch(attribute_mask, batch).bool()
            if (
                attribute_mask.ndim != 2
                or attribute_mask.shape != source.shape[:2]
            ):
                raise ValueError(
                    f"Attribute feature mask {attribute_mask.shape} does not "
                    f"match token features {source.shape}"
                )
            if not torch.all(attribute_mask.any(dim=1)):
                raise ValueError("Each V9 attribute must contain a valid token")
            attribute = source
        parameter_dtype = next(self.parameters()).dtype
        return (
            attribute.to(dtype=parameter_dtype),
            context_tokens.to(dtype=parameter_dtype),
            context_mask,
            attribute_mask,
        )

    def _fused_attribute(
        self,
        attribute: torch.Tensor,
        context_tokens: torch.Tensor,
        context_mask: torch.Tensor,
        attribute_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.mode == "v9-1":
            context = masked_mean_pool(context_tokens, context_mask)
            if attribute.ndim == 3:
                context = context[:, None, :].expand(
                    -1, attribute.shape[1], -1
                )
            joint = torch.cat((attribute, context), dim=-1)
            hidden = torch.nn.functional.silu(self.context_joint(joint))
            correction = self.context_correction(hidden)
            gate = torch.sigmoid(self.context_gate(joint))
            fused = attribute + self.alpha * gate * correction
        else:
            query_tokens = (
                attribute[:, None, :] if attribute.ndim == 2 else attribute
            )
            batch, query_length = query_tokens.shape[:2]
            context_length = context_tokens.shape[1]
            head_dim = self.hidden_dim // self.num_heads
            query = self.context_query(query_tokens).view(
                batch, query_length, self.num_heads, head_dim
            ).transpose(1, 2)
            key = self.context_key(context_tokens).view(
                batch, context_length, self.num_heads, head_dim
            ).transpose(1, 2)
            value = self.context_value(context_tokens).view(
                batch, context_length, self.num_heads, head_dim
            ).transpose(1, 2)
            scores = torch.matmul(query, key.transpose(-2, -1)).float()
            scores = scores / math.sqrt(head_dim)
            valid = context_mask.to(
                device=scores.device, dtype=torch.bool
            )[:, None, None, :]
            attention = torch.softmax(
                scores.masked_fill(~valid, -torch.inf), dim=-1
            ).to(value.dtype)
            attended = torch.matmul(attention, value).transpose(1, 2).reshape(
                batch, query_length, self.hidden_dim
            )
            if attribute.ndim == 2:
                attended = attended[:, 0, :]
            correction = self.context_output(attended)
            gate = torch.sigmoid(
                self.context_gate(torch.cat((attribute, attended), dim=-1))
            )
            fused = attribute + self.alpha * gate * correction
        if attribute_mask is not None:
            fused = fused * attribute_mask.to(
                device=fused.device, dtype=fused.dtype
            ).unsqueeze(-1)
        return fused

    def _branch_residuals(
        self, source: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute independent or hierarchical neutral/odd/even responses."""
        neutral = self.neutral(source)
        mode = self.hierarchical_variant
        if mode == "none":
            return neutral, self.direction(source), self.strength(source)

        neutral_state = source + neutral
        if mode == "v1":
            direction = self.direction(neutral_state)
            strength = self.strength(
                torch.cat((neutral_state, direction), dim=-1)
            )
        elif mode == "v2":
            direction = self.direction(torch.cat((source, neutral), dim=-1))
            strength = self.strength(
                torch.cat((source, neutral, direction), dim=-1)
            )
        elif mode == "v3":
            direction = self.direction(
                torch.cat((source, neutral_state), dim=-1)
            )
            strength = self.strength(
                torch.cat((source, neutral_state, direction), dim=-1)
            )
        else:
            direction = self.direction(neutral_state)
            rms = (
                direction.float().square().mean(dim=-1, keepdim=True)
                .add(self.eps).sqrt()
            )
            gate = torch.sigmoid(self.odd_gate_logit).to(direction.dtype)
            odd_state = neutral_state + gate * (
                direction / rms.to(direction.dtype)
            )
            strength = self.strength(odd_state)
        return neutral, direction, strength

    def forward(
        self,
        source: torch.Tensor,
        lambdas: torch.Tensor,
        context_tokens: torch.Tensor,
        context_mask: torch.Tensor,
        attribute_mask: torch.Tensor | None = None,
        return_components: bool = False,
    ):
        original_dtype = source.dtype
        prepared = self._prepare_conditions(
            source, context_tokens, context_mask, attribute_mask
        )
        attribute, context_tokens, context_mask, attribute_mask = prepared
        if self.mode in ("v9-1", "v9-2"):
            branch_source = self._fused_attribute(
                attribute, context_tokens, context_mask, attribute_mask
            )
            film = None
        else:
            branch_source = attribute
            context = masked_mean_pool(context_tokens, context_mask)
            if attribute.ndim == 3:
                context = context[:, None, :].expand(
                    -1, attribute.shape[1], -1
                )
            hidden = torch.nn.functional.silu(
                self.film_joint(torch.cat((attribute, context), dim=-1))
            )
            film_values = self.film_output(hidden)
            film = film_values.view(*attribute.shape[:-1], 3, self.dim)

        branch_source = branch_source.to(dtype=original_dtype)
        if branch_source.ndim == 2:
            branch_source = branch_source[:, None, :].expand(
                -1, source.shape[1], -1
            )
        if attribute_mask is not None:
            branch_source = branch_source * attribute_mask.to(
                device=branch_source.device, dtype=branch_source.dtype
            ).unsqueeze(-1)
        neutral, direction_residual, strength_residual = (
            self._branch_residuals(branch_source)
        )
        if film is not None:
            factors = 1.0 + self.alpha * film
            if film.ndim == 3:
                neutral_factor = factors[:, 0, None, :]
                direction_factor = factors[:, 1, None, :]
                strength_factor = factors[:, 2, None, :]
            else:
                neutral_factor = factors[:, :, 0, :]
                direction_factor = factors[:, :, 1, :]
                strength_factor = factors[:, :, 2, :]
            neutral = neutral * neutral_factor.to(neutral.dtype)
            direction_residual = direction_residual * direction_factor.to(
                direction_residual.dtype)
            strength_residual = strength_residual * strength_factor.to(
                strength_residual.dtype)

        lambdas = lambdas.to(source.device, torch.float32)
        if lambdas.ndim != 1 or lambdas.shape[0] != source.shape[0]:
            raise ValueError("Expected one V9 lambda per source batch item")
        shape = (lambdas.shape[0],) + (1,) * (source.ndim - 1)
        # Keep the scale curves in fp32, matching BranchedAdapter/V7 exactly.
        # Casting them to bf16 here would change the accumulation order and
        # make a zero-initialized V9 differ from V7 by one quantization unit.
        odd = torch.tanh(lambdas / self.tau).reshape(shape)
        even = (
            torch.sqrt(lambdas.square() + self.eps) - math.sqrt(self.eps)
        ).reshape(shape)
        direction = odd * direction_residual
        strength = even * strength_residual
        if self.branch_combination == "additive":
            # Preserve the original V9 accumulation path exactly.
            output = neutral + direction + strength
        else:
            # Stable residual product:
            #   (1 + direction) * (1 + strength) - 1
            # = direction + strength + direction * strength.
            # Direct multiplication of two zero-initialized LoRA residuals
            # would give both branches zero gradients. Identity offsets retain
            # first-order gradients and preserve the odd/even interpretation.
            direction = direction * (1.0 + strength)
            output = neutral + direction + strength
        components = (neutral, direction, strength)
        if return_components:
            return output.to(original_dtype), components
        return output.to(original_dtype)
class V10NeutralAnchoredParityAdapter(nn.Module):
    """Configurable neutral calibration with per-attribute odd/even LoRAs.

    V10 keeps V9-2's attribute-query context attention, but reorganizes the
    three residual branches. V10 evaluates Neutral once for the complete set;
    V10-2 evaluates one shared Neutral LoRA independently for every attribute
    and aligns its output to that attribute's prompt tokens. Odd and Even are
    identical in both variants.

    All three branches are ordinary low-rank down/up mappings. There is no
    semantic basis dictionary, router, hypernetwork, or branch multiplication.
    """

    def __init__(
        self,
        dim: int,
        rank: int = 64,
        hidden_dim: int = 256,
        num_heads: int = 4,
        alpha: float = 0.1,
        tau: float = 1.0,
        eps: float = 1e-6,
        neutral_mode: str = "set",
    ):
        super().__init__()
        if hidden_dim <= 0 or num_heads <= 0:
            raise ValueError("V10 context dimensions and heads must be positive")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"attribute_context_dim={hidden_dim} must be divisible by "
                f"attribute_context_heads={num_heads}"
            )
        if alpha < 0:
            raise ValueError("attribute_context_alpha must be non-negative")
        if tau <= 0 or eps <= 0:
            raise ValueError("V10 tau and eps must be positive")
        if neutral_mode not in ("set", "per_attribute"):
            raise ValueError(
                "V10 neutral_mode must be 'set' or 'per_attribute'"
            )

        self.dim = int(dim)
        self.neutral_mode = neutral_mode
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.eps = float(eps)

        self.context_query = nn.Linear(dim, hidden_dim)
        self.context_key = nn.Linear(dim, hidden_dim)
        self.context_value = nn.Linear(dim, hidden_dim)
        self.context_output = nn.Linear(hidden_dim, dim)
        self.context_gate = nn.Linear(dim + hidden_dim, dim)
        nn.init.zeros_(self.context_output.weight)
        nn.init.zeros_(self.context_output.bias)
        nn.init.zeros_(self.context_gate.weight)
        nn.init.constant_(self.context_gate.bias, -2.0)

        # All responses are direct LoRAs with no basis dictionary or router.
        neutral_input_dim = 2 * dim if neutral_mode == "set" else dim
        self.neutral = LowRankBranch(neutral_input_dim, dim, rank)
        self.odd = LowRankBranch(2 * dim, dim, rank)
        self.even = LowRankBranch(2 * dim, dim, rank)

    def _fused_attribute(
        self,
        attribute: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        attribute_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, attribute_length = attribute.shape[:2]
        context_length = context.shape[1]
        head_dim = self.hidden_dim // self.num_heads
        query = self.context_query(attribute).view(
            batch, attribute_length, self.num_heads, head_dim
        ).transpose(1, 2)
        key = self.context_key(context).view(
            batch, context_length, self.num_heads, head_dim
        ).transpose(1, 2)
        value = self.context_value(context).view(
            batch, context_length, self.num_heads, head_dim
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)).float()
        scores = scores / math.sqrt(head_dim)
        valid = context_mask.bool()[:, None, None, :]
        attention = torch.softmax(
            scores.masked_fill(~valid, -torch.inf), dim=-1
        ).to(value.dtype)
        attended = torch.matmul(attention, value).transpose(1, 2).reshape(
            batch, attribute_length, self.hidden_dim
        )
        correction = self.context_output(attended)
        gate = torch.sigmoid(
            self.context_gate(torch.cat((attribute, attended), dim=-1))
        )
        fused = attribute + self.alpha * gate * correction
        return fused * attribute_mask.to(fused.dtype).unsqueeze(-1)

    def forward(
        self,
        context: torch.Tensor,
        conditions: list[AttributeConditioningItem],
        return_components: bool = False,
    ):
        if context.ndim != 3:
            raise ValueError(f"Expected V10 context [B,T,D], got {context.shape}")
        if not conditions:
            raise ValueError("V10 requires at least one attribute condition")

        original_dtype = context.dtype
        parameter_dtype = next(self.parameters()).dtype
        batch, prompt_length, dim = context.shape
        if dim != self.dim:
            raise ValueError(
                f"V10 context dimension {dim} does not match adapter {self.dim}"
            )

        first_mask = conditions[0].attribute_context_mask
        if first_mask is None:
            raise RuntimeError("V10 requires the positive-prompt context mask")
        prompt_mask = _expand_batch(first_mask, batch).bool()
        if prompt_mask.shape != context.shape[:2]:
            raise ValueError(
                f"V10 prompt mask {prompt_mask.shape} does not match "
                f"context {context.shape[:2]}"
            )
        context_work = context.to(dtype=parameter_dtype)

        fused_attributes = []
        pooled_attributes = []
        for condition in conditions:
            feature = condition.attribute_feature
            feature_mask = condition.attribute_feature_mask
            if feature is None or feature_mask is None:
                raise RuntimeError(
                    "V10 requires token-level attribute features and masks"
                )
            feature = _expand_batch(feature, batch).to(dtype=parameter_dtype)
            feature_mask = _expand_batch(feature_mask, batch).bool()
            if feature.ndim != 3 or feature_mask.shape != feature.shape[:2]:
                raise ValueError(
                    "V10 attribute features/masks must be [B,K,D]/[B,K], got "
                    f"{feature.shape}/{feature_mask.shape}"
                )
            if feature.shape[-1] != self.dim:
                raise ValueError("V10 attribute feature dimension mismatch")
            if not torch.all(feature_mask.any(dim=1)):
                raise ValueError("Each V10 attribute must contain a valid token")
            condition_mask = condition.attribute_context_mask
            if condition_mask is not None:
                condition_mask = _expand_batch(condition_mask, batch).bool()
                if not torch.equal(condition_mask, prompt_mask):
                    raise ValueError(
                        "All V10 attributes must use the same positive-prompt mask"
                    )
            fused = self._fused_attribute(
                feature, context_work, prompt_mask, feature_mask
            )
            fused_attributes.append(fused)
            pooled_attributes.append(masked_mean_pool(fused, feature_mask))

        if self.neutral_mode == "set":
            # Mean pooling is permutation invariant and does not grow with K.
            set_representation = torch.stack(
                pooled_attributes, dim=0
            ).mean(dim=0)
            neutral_source = torch.cat(
                (
                    context_work,
                    set_representation[:, None, :].expand(
                        -1, prompt_length, -1
                    ),
                ),
                dim=-1,
            )
            neutral = self.neutral(neutral_source)
            neutral_components = [neutral]
        else:
            neutral = torch.zeros_like(context_work)
            neutral_components = []
            for fused, condition in zip(fused_attributes, conditions):
                attribute_neutral = self.neutral(fused)
                attribute_neutral = _apply_attribute_token_alignment(
                    attribute_neutral, condition, prompt_length
                )
                neutral = neutral + attribute_neutral
                neutral_components.append(attribute_neutral)
        anchor = context_work + neutral
        anchor_pooled = masked_mean_pool(anchor, prompt_mask)

        combined = neutral
        components = list(neutral_components)
        for fused, condition in zip(fused_attributes, conditions):
            lambdas = condition.lambdas
            if lambdas is None:
                raise RuntimeError("V10 attribute scale is missing")
            lambdas = lambdas.to(context.device, torch.float32)
            if lambdas.ndim != 1:
                raise ValueError("V10 expects one-dimensional attribute scales")
            if lambdas.shape[0] == 1 and batch != 1:
                lambdas = lambdas.expand(batch)
            if lambdas.shape[0] != batch:
                raise ValueError(
                    f"V10 scale batch {lambdas.shape[0]} does not match {batch}"
                )

            response_source = torch.cat(
                (
                    fused,
                    anchor_pooled[:, None, :].expand(-1, fused.shape[1], -1),
                ),
                dim=-1,
            )
            direction_residual = self.odd(response_source)
            strength_residual = self.even(response_source)
            shape = (batch,) + (1,) * (direction_residual.ndim - 1)
            odd_scale = torch.tanh(lambdas / self.tau).reshape(shape)
            even_scale = (
                torch.sqrt(lambdas.square() + self.eps)
                - math.sqrt(self.eps)
            ).reshape(shape)
            direction = odd_scale * direction_residual
            strength = even_scale * strength_residual

            direction = _apply_attribute_token_alignment(
                direction, condition, prompt_length
            )
            strength = _apply_attribute_token_alignment(
                strength, condition, prompt_length
            )
            combined = combined + direction + strength
            components.extend((direction, strength))

        if return_components:
            return combined.to(original_dtype), tuple(
                component.to(original_dtype) for component in components
            )
        return combined.to(original_dtype)

class HierarchicalParityAdapter(nn.Module):
    """Optional hierarchical neutral/odd/even adapter for V6 and masked V7."""
    MODES = ("v1", "v2", "v3", "v4")
    def __init__(self, dim, rank=64, mode="v1", tau=1.0, eps=1e-6, gate_init=0.01):
        super().__init__()
        if mode not in self.MODES: raise ValueError(f"Unknown hierarchical parity mode {mode!r}")
        if not 0.0 < gate_init < 1.0: raise ValueError("hierarchical_gate_init must be between 0 and 1")
        self.mode,self.tau,self.eps=mode,float(tau),float(eps)
        self.neutral=LowRankBranch(dim,dim,rank)
        self.direction=LowRankBranch(dim if mode in ("v1","v4") else 2*dim,dim,rank)
        self.strength=LowRankBranch({"v1":2,"v2":3,"v3":3,"v4":1}[mode]*dim,dim,rank)
        if mode=="v4": self.odd_gate_logit=nn.Parameter(torch.tensor(math.log(gate_init/(1.0-gate_init))))
        else: self.register_parameter("odd_gate_logit",None)
    def _residuals(self,h):
        n=self.neutral(h); hn=h+n
        if self.mode=="v1":
            ro=self.direction(hn); re=self.strength(torch.cat((hn,ro),dim=-1))
        elif self.mode=="v2":
            ro=self.direction(torch.cat((h,n),dim=-1)); re=self.strength(torch.cat((h,n,ro),dim=-1))
        elif self.mode=="v3":
            ro=self.direction(torch.cat((h,hn),dim=-1)); re=self.strength(torch.cat((h,hn,ro),dim=-1))
        else:
            ro=self.direction(hn)
            rms=ro.float().square().mean(dim=-1,keepdim=True).add(self.eps).sqrt()
            ho=hn+torch.sigmoid(self.odd_gate_logit).to(ro.dtype)*(ro/rms.to(ro.dtype))
            re=self.strength(ho)
        return n,ro,re
    def forward(self,source,lambdas,return_components=False):
        if source.ndim!=3: raise ValueError(f"Expected source [B,L,D], got {source.shape}")
        lambdas=lambdas.to(source.device,torch.float32)
        if lambdas.ndim!=1 or lambdas.shape[0]!=source.shape[0]: raise ValueError("Expected one lambda per batch item")
        shape=(lambdas.shape[0],)+(1,)*(source.ndim-1)
        odd=torch.tanh(lambdas/self.tau).reshape(shape).to(source.dtype)
        even=(torch.sqrt(lambdas.square()+self.eps)-math.sqrt(self.eps)).reshape(shape).to(source.dtype)
        n,ro,re=self._residuals(source); d=odd*ro; strength=even*re; output=n+d+strength
        if return_components: return output.to(source.dtype),(n,d,strength)
        return output.to(source.dtype)


class T5OutputAdapter(nn.Module):
    def __init__(
        self,
        dim,
        state,
        rank=64,
        three_branch=False,
        attribute_conditioned=False,
        product_mode=None,
        hierarchical_parity_variant="none",
        hierarchical_gate_init=0.01,
        transferable_control_variant="none",
        transferable_router_dim=128,
        transferable_router_temperature=1.0,
        transferable_tau_min=0.2,
        transferable_tau_max=3.0,
        transferable_even_power_min=0.5,
        transferable_even_power_max=2.0,
        transferable_even_power_init=1.0,
        transferable_scale_anchor=3.0,
        transferable_semantic_basis_count=8,
        transferable_semantic_topk=2,
        transferable_semantic_basis_rank=None,
        contextual_variant="none",
        attribute_context_dim=256,
        attribute_context_heads=4,
        attribute_context_alpha=0.1,
        v9_attribute_pooling=True,
        v9_branch_combination="additive",
        **kwargs,
    ):
        super().__init__()
        self.state = state
        self.attribute_conditioned = attribute_conditioned
        self.contextual_variant = contextual_variant
        self.v9_attribute_pooling = parse_bool_value(v9_attribute_pooling)
        if contextual_variant != "none":
            allowed_contextual = (
                *V9ContextualParityAdapter.MODES, "v10", "v10-2"
            )
            if contextual_variant not in allowed_contextual:
                raise ValueError(
                    f"Unknown contextual variant {contextual_variant!r}"
                )
            if not attribute_conditioned or not state.attribute_token_masking:
                raise ValueError(
                    "V9/V10 require attribute conditioning and token masking"
                )
            if (
                product_mode is not None
                or not three_branch
                or transferable_control_variant != "none"
            ):
                raise ValueError(
                    "V9/V10 cannot be combined with product or transferable "
                    "adapter modes"
                )
            if contextual_variant in ("v10", "v10-2"):
                if self.v9_attribute_pooling:
                    raise ValueError(
                        "V10 requires token-level attributes "
                        "(v9_attribute_pooling=False)"
                    )
                if hierarchical_parity_variant != "none":
                    raise ValueError(
                        "V10 uses fixed neutral-anchored parallel LoRAs and "
                        "does not support hierarchical parity"
                    )
                if v9_branch_combination != "additive":
                    raise ValueError(
                        "V10 has a fixed additive odd/even composition"
                    )
                self.adapter = V10NeutralAnchoredParityAdapter(
                    dim,
                    rank=rank,
                    hidden_dim=attribute_context_dim,
                    num_heads=attribute_context_heads,
                    alpha=attribute_context_alpha,
                    neutral_mode=(
                        "set" if contextual_variant == "v10"
                        else "per_attribute"
                    ),
                    **kwargs,
                )
            else:
                if (
                    hierarchical_parity_variant != "none"
                    and contextual_variant != "v9-2"
                ):
                    raise ValueError(
                        "Hierarchical V9 parity is supported only by v9-2"
                    )
                self.adapter = V9ContextualParityAdapter(
                    dim, rank=rank, mode=contextual_variant,
                    hidden_dim=attribute_context_dim,
                    num_heads=attribute_context_heads,
                    alpha=attribute_context_alpha,
                    attribute_pooling=self.v9_attribute_pooling,
                    branch_combination=v9_branch_combination,
                    hierarchical_variant=hierarchical_parity_variant,
                    hierarchical_gate_init=hierarchical_gate_init,
                    **kwargs
                )
        elif transferable_control_variant != "none":
            if hierarchical_parity_variant != "none":
                raise ValueError(
                    "transferable_control_variant and hierarchical_parity_variant "
                    "are mutually exclusive"
                )
            if product_mode is not None or not three_branch:
                raise ValueError(
                    "Transferable control requires a T5 three-branch variant"
                )
            if attribute_conditioned and not state.attribute_token_masking:
                raise ValueError(
                    "Transferable V7 requires attribute_token_masking=True"
                )
            self.adapter = TransferableParityAdapter(
                dim,
                rank=rank,
                mode=transferable_control_variant,
                router_dim=transferable_router_dim,
                router_temperature=transferable_router_temperature,
                tau_min=transferable_tau_min,
                tau_max=transferable_tau_max,
                even_power_min=transferable_even_power_min,
                even_power_max=transferable_even_power_max,
                even_power_init=transferable_even_power_init,
                scale_anchor=transferable_scale_anchor,
                semantic_basis_count=transferable_semantic_basis_count,
                semantic_topk=transferable_semantic_topk,
                semantic_basis_rank=transferable_semantic_basis_rank,
                **kwargs,
            )
        elif hierarchical_parity_variant != "none":
            if product_mode is not None or not three_branch:
                raise ValueError(
                    "Hierarchical parity requires a T5 three-branch variant"
                )
            if attribute_conditioned and not state.attribute_token_masking:
                raise ValueError(
                    "Attribute-conditioned hierarchical parity requires "
                    "attribute_token_masking=True (masked V7)"
                )
            self.adapter = HierarchicalParityAdapter(
                dim, rank=rank, mode=hierarchical_parity_variant,
                gate_init=hierarchical_gate_init, **kwargs
            )
        elif product_mode is None:
            self.adapter = BranchedAdapter(dim, dim, rank, three_branch, **kwargs)
        else:
            # tau belongs to the original additive odd/even parameterization.
            product_kwargs = {
                key: value for key, value in kwargs.items()
                if key in {"eps", "initial_strength"}
            }
            self.adapter = ProductAdapter(
                dim, dim, rank, mode=product_mode, **product_kwargs
            )

    def _condition_residual(self, context, condition, return_components=False):
        source = condition.attribute_feature if self.attribute_conditioned else context
        if source is None or condition.lambdas is None:
            raise RuntimeError("Conditional adapter state has not been populated")
        source = _expand_batch(source, context.shape[0])
        if source.ndim == 2:
            source = source[:, None, :].expand(-1, context.shape[1], -1)
        if self.contextual_variant != "none":
            if (
                condition.attribute_context_tokens is None
                or condition.attribute_context_mask is None
            ):
                raise RuntimeError("V9 context features have not been populated")
            adapter_output = self.adapter(
                source, condition.lambdas,
                condition.attribute_context_tokens,
                condition.attribute_context_mask,
                condition.attribute_feature_mask,
                return_components=return_components,
            )
        else:
            adapter_output = self.adapter(
                source, condition.lambdas,
                return_components=return_components
            )
        if return_components:
            residual, components = adapter_output
        else:
            residual = adapter_output
            components = None
        if self.attribute_conditioned:
            if self.contextual_variant != "none" and not self.v9_attribute_pooling:
                residual = _apply_attribute_token_alignment(
                    residual, condition, context.shape[1]
                )
                if return_components:
                    components = tuple(
                        _apply_attribute_token_alignment(
                            component, condition, context.shape[1]
                        )
                        for component in components
                    )
            else:
                residual = _apply_attribute_token_mask(residual, condition)
                if return_components:
                    components = tuple(
                        _apply_attribute_token_mask(component, condition)
                        for component in components
                    )
        return residual, components

    def forward(self, context):
        conditions = self.state.attribute_conditions
        if self.contextual_variant in ("v10", "v10-2"):
            v10_conditions = conditions if conditions else [self.state]
            adapter_output = self.adapter(
                context,
                v10_conditions,
                return_components=self.state.record_residuals,
            )
            if self.state.record_residuals:
                residual, components = adapter_output
                self.state.residual_records.append((components, context))
            else:
                residual = adapter_output
            return context + residual.to(dtype=context.dtype)

        if conditions:
            if not self.attribute_conditioned or self.contextual_variant == "none":
                raise RuntimeError(
                    "Parallel multi-attribute inference is supported only by V9"
                )
            combined = torch.zeros_like(context)
            recorded_components = []
            for condition in conditions:
                residual, components = self._condition_residual(
                    context, condition, self.state.record_residuals
                )
                # Every residual is computed from the same original context.
                combined = combined + residual.to(dtype=context.dtype)
                if components is not None:
                    recorded_components.extend(components)
            if self.state.record_residuals:
                self.state.residual_records.append(
                    (tuple(recorded_components), context)
                )
            return context + combined

        residual, components = self._condition_residual(
            context, self.state, self.state.record_residuals
        )
        if self.state.record_residuals:
            self.state.residual_records.append((components, context))
        residual = residual.to(dtype=context.dtype)
        return context + residual


class ConditionalLoRALinear(nn.Module):
    """Frozen base projection plus lambda-conditioned low-rank branches."""

    def __init__(self, base, state, rank=16, three_branch=False,
                 attribute_conditioned=False, condition_dim=None, **kwargs):
        super().__init__()
        self.base = base
        self.state = state
        self.attribute_conditioned = attribute_conditioned
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        adapter_in_dim = (
            condition_dim
            if attribute_conditioned and condition_dim is not None
            else base.in_features
        )
        self.adapter = BranchedAdapter(
            adapter_in_dim, base.out_features, rank, three_branch, **kwargs
        )

    def forward(self, x):
        output = self.base(x)
        if not self.state.enabled:
            return output
        source = self.state.attribute_feature if self.attribute_conditioned else x
        if source is None or self.state.lambdas is None:
            raise RuntimeError("Conditional adapter state has not been populated")
        source = _expand_batch(source, x.shape[0])
        if source.ndim == 2:
            source = source[:, None, :].expand(-1, x.shape[1], -1)
        adapter_output = self.adapter(
            source, self.state.lambdas, return_components=self.state.record_residuals
        )
        if self.state.record_residuals:
            residual, components = adapter_output
        else:
            residual = adapter_output
        if self.attribute_conditioned:
            residual = _apply_attribute_token_mask(residual, self.state)
            if self.state.record_residuals:
                components = tuple(
                    _apply_attribute_token_mask(component, self.state)
                    for component in components
                )
        if self.state.record_residuals:
            self.state.residual_records.append((components, output))
        residual = residual.to(dtype=output.dtype)
        return output + residual


def install_cross_attention_adapters(dit, state, **kwargs):
    count = 0
    for block in dit.blocks:
        cross = block.cross_attn
        cross.k = ConditionalLoRALinear(cross.k, state, **kwargs)
        cross.v = ConditionalLoRALinear(cross.v, state, **kwargs)
        count += 2
    return count
