# src/method/utils.py
from __future__ import annotations
from typing import Any, Optional, List
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------- tiny shared utils -----------------
def forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def disable_dropout(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.eval()


def bn_modules(model: nn.Module) -> List[nn.Module]:
    return [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]


def bn_affine_params_only(model: nn.Module) -> List[nn.Parameter]:
    # 1) freeze all
    for p in model.parameters():
        p.requires_grad_(False)

    # 2) unfreeze BN affine
    ps: List[nn.Parameter] = []
    for m in bn_modules(model):
        if m.weight is not None:
            m.weight.requires_grad_(True); ps.append(m.weight)
        if m.bias is not None:
            m.bias.requires_grad_(True); ps.append(m.bias)
    return ps

def set_bn_train_only(model: nn.Module) -> None:
    """
    Set model to eval(), then set all BN layers to train().
    Effect:
      - BN uses batch stats and updates running_mean/var (if track_running_stats=True)
      - Other layers stay in eval mode (deterministic)
    """
    model.eval()
    for m in bn_modules(model):
        m.train()


def set_bn_eval_only(model: nn.Module) -> None:
    """
    Set model to eval(), and ensure BN layers are also eval().
    Effect:
      - BN uses running stats and does NOT update them
      - Entire model deterministic
    """
    model.eval()
    for m in bn_modules(model):
        m.eval()

# ----------------- entropy helpers -----------------
def entropy_softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Entropy for single-label classification.
    Supports binary logits (B,1) by using sigmoid binary entropy.
    """
    if logits.ndim == 1:
        logits = logits.unsqueeze(1)
    if logits.shape[1] == 1:
        p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        return (-(p * torch.log(p) + (1 - p) * torch.log(1 - p))).squeeze(1)

    p = torch.softmax(logits, dim=1).clamp(1e-6, 1.0)
    return -(p * torch.log(p)).sum(dim=1)


def entropy_multilabel(logits: torch.Tensor) -> torch.Tensor:
    """
    Multi-label entropy: mean binary entropy over classes.
    logits: (B,C) or (B,1)
    """
    if logits.ndim == 1:
        logits = logits.unsqueeze(1)
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    ent = -(p * torch.log(p) + (1 - p) * torch.log(1 - p))
    return ent.mean(dim=1)


@torch.jit.script
def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def is_binary_logits(logits: torch.Tensor) -> bool:
    return logits.ndim == 2 and logits.shape[1] == 1


def as_2class_if_binary(logits: torch.Tensor) -> torch.Tensor:
    """
    (B,1) -> (B,2) as [-z, z]
    """
    if logits.ndim == 2 and logits.shape[1] == 1:
        z = logits.squeeze(1)
        return torch.stack([-z, z], dim=1)
    return logits


def deyo_entropy(logits: torch.Tensor, multilabel: bool) -> torch.Tensor:
    logits = as_2class_if_binary(logits)
    return entropy_multilabel(logits) if multilabel else softmax_entropy(logits)


def top1_prob(logits: torch.Tensor, multilabel: bool) -> torch.Tensor:
    """
    Return p(top1).
    For multilabel, uses sigmoid and take max-prob label.
    """
    logits = as_2class_if_binary(logits)
    if multilabel:
        p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
        return p.max(dim=1).values
    p = torch.softmax(logits, dim=1)
    return p.max(dim=1).values


# ----------------- simple 1D aug -----------------
def aug1d_mask_mean(x: torch.Tensor, ratio: float = 0.15) -> torch.Tensor:
    """
    1D occlusion: replace a random time window by per-lead mean.
    Works well even for batch=1.
    """
    B, C, L = x.shape
    w = max(1, int(L * float(ratio)))
    start = torch.randint(0, max(1, L - w + 1), (B,), device=x.device)
    mu = x.mean(dim=2, keepdim=True)  # (B,C,1)
    y = x.clone()
    for i in range(B):
        s = int(start[i].item())
        y[i, :, s : s + w] = mu[i]
    return y


def magnitude_warping(x: torch.Tensor, sigma: float = 0.2, knots: int = 4) -> torch.Tensor:
    """
    Magnitude Warping (time-series aug): multiply smooth random curves.
    x: (B,C,T)
    """
    B, C, L = x.shape
    warps = torch.normal(mean=1.0, std=sigma, size=(B, C, knots), device=x.device)
    warps = F.interpolate(warps.view(B * C, 1, knots), size=L, mode="linear", align_corners=True)
    return x * warps.view(B, C, L)


# ----------------- config helpers -----------------
def get_method_name(cfg: Any) -> str:
    """
    Supports:
      - cfg.method = "tent"
      - cfg.method.name = "tent"
    """
    if hasattr(cfg, "method"):
        m = cfg.method
        if isinstance(m, str):
            return m.lower()
        if hasattr(m, "name"):
            return str(m.name).lower()
    return "source_only"


def is_multilabel(cfg: Any) -> bool:
    try:
        return bool(getattr(getattr(cfg, "task", None), "is_multilabel", False))
    except Exception:
        return False


# ----------------- feature hook utils -----------------
class FeatureHook:
    """Captures input to a module (features)."""
    def __init__(self, module: nn.Module):
        self.feat = None
        self.hook = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inputs, output):
        self.feat = inputs[0]

    def close(self):
        self.hook.remove()


def get_feature_layer(model: nn.Module) -> nn.Module:
    """
    Find the last Linear layer to attach a feature hook.
    """
    for m in reversed(list(model.modules())):
        if isinstance(m, nn.Linear):
            return m
    return list(model.children())[-1]
