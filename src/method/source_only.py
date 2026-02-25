# src/method/source_only.py
from __future__ import annotations
from typing import Any
import torch
import torch.nn as nn

from .base import Adapter
from .utils import forward, disable_dropout


class SourceOnly(Adapter):
    """
    No adaptation. Always run frozen inference.
    """
    requires_grad = False

    def __init__(self, model: nn.Module, cfg: Any, device: torch.device):
        super().__init__(model, cfg, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        disable_dropout(self.model)
        with torch.no_grad():
            return forward(self.model, x)
