# src/method/base.py
from __future__ import annotations
from typing import Any
import torch
import torch.nn as nn


class Adapter:
    """
    Base class for all test-time adaptation (TTA) methods.

    Conventions:
    - self.adapt = True  -> adaptation mode (may update parameters / stats)
    - self.adapt = False -> frozen inference mode (no updates, safe for eval pass)
    - reset() is an episodic hook (optional)
    """
    requires_grad: bool = False

    def __init__(self, model: nn.Module, cfg: Any, device: torch.device):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.adapt: bool = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def reset(self) -> None:
        """Optional episodic reset hook."""
        return
