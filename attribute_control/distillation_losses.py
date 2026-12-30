"""Noise-space distillation objectives shared by V9 pool/nopool training."""
from __future__ import annotations
import torch
import torch.nn.functional as F

SUPPORTED_DISTILLATION_LOSSES = (
    "original", "loss-v4", "loss-v5", "loss-v6",
    "loss-v7", "loss-v12", "loss-v12-kd", "loss-v13", "nccd",
)

def _mse(a, b):
    return F.mse_loss(a.float(), b.detach().float())

def linear_teacher(v0, v_pos, v_neg, scales):
    direction = v_pos - v_neg
    shape = (scales.shape[0],) + (1,) * (v0.ndim - 1)
    # Preserve the legacy KD expression exactly: FP32 scales promote BF16
    # predictions before multiplication instead of being quantized to BF16.
    return v0 + scales.reshape(shape) * direction

def parity_teacher(v0, v_pos, v_neg, scales, anchor):
    if anchor <= 0:
        raise ValueError("teacher_anchor_scale must be positive")
    odd = (v_pos - v_neg) * 0.5
    even = (v_pos + v_neg) * 0.5 - v0
    shape = (scales.shape[0],) + (1,) * (v0.ndim - 1)
    s = (scales / anchor).reshape(shape)
    return v0 + s * odd + s.square() * even

def loss_v4(pred_neg, pred_zero, pred_pos, magnitude, teacher_direction, kd, alpha, beta):
    shape = (magnitude.shape[0],) + (1,) * (pred_pos.ndim - 1)
    odd_s = (pred_pos - pred_neg) * 0.5
    even_s = (pred_pos + pred_neg) * 0.5 - pred_zero
    odd_t = magnitude.reshape(shape).to(odd_s.dtype) * teacher_direction
    return kd + alpha * _mse(odd_s, odd_t) + beta * even_s.float().square().mean()

def loss_v6(positive_zero, negative_zero, kd, alpha):
    # Both inputs are Student predictions produced by the shared adapter.
    # Keep gradients through both directions; `_mse` intentionally detaches
    # its second argument and is reserved for Teacher-supervised terms.
    consistency = F.mse_loss(positive_zero.float(), negative_zero.float())
    return kd + alpha * consistency

def response_loss(pred, pred_zero, scales, teacher_direction):
    shape = (scales.shape[0],) + (1,) * (pred.ndim - 1)
    target = scales.reshape(shape).to(pred.dtype) * teacher_direction
    return _mse(pred - pred_zero, target)

def loss_v7(pred, pred_zero, scales, teacher_direction, kd, alpha):
    return kd + alpha * response_loss(pred, pred_zero, scales, teacher_direction)

def loss_v12(pred, pred_zero, scales, teacher_direction, v0, alpha, beta, include_kd, kd):
    neutral = _mse(pred_zero, v0.expand_as(pred_zero))
    response = response_loss(pred, pred_zero, scales, teacher_direction)
    base = kd if include_kd else pred.new_zeros((), dtype=torch.float32)
    return base + alpha * response + beta * neutral

def loss_v13(pred, pred_zero, scales, teacher_direction, gamma, eps):
    response = (pred - pred_zero).float().flatten(1)
    shape = (scales.shape[0],) + (1,) * (teacher_direction.ndim - 1)
    target = (scales.reshape(shape) * teacher_direction).float().flatten(1)
    valid = scales.ne(0)
    if not valid.any():
        # A scale batch can be all-zero (for example SCALE_BATCH_SIZE=1).
        # Return a graph-connected zero so distributed backward remains valid.
        return response.sum() * 0.0
    response, target = response[valid], target[valid]
    direction = 1.0 - F.cosine_similarity(response, target, dim=1, eps=eps)
    magnitude = (
        torch.log(response.norm(dim=1) + eps)
        - torch.log(target.norm(dim=1) + eps)
    ).square()
    return direction.mean() + gamma * magnitude.mean()
