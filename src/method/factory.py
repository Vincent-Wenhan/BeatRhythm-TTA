# src/method/factory.py
from __future__ import annotations
from typing import Any
import torch
import torch.nn as nn

from .utils import get_method_name

from .source_only import SourceOnly

from .beatrhythmtta import BeatRhythmTTA

def build_adapter(cfg: Any, model: nn.Module, device: torch.device):
    name = get_method_name(cfg)

    if name in ("none", "source", "source_only"):
        return SourceOnly(model, cfg, device)

    if name == "beatrhythmtta":
        return BeatRhythmTTA(model, cfg, device)

    # fallback
    return SourceOnly(model, cfg, device)
