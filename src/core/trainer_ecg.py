from __future__ import annotations
from typing import Dict, Any

import torch
import torch.nn as nn

from .trainer_base import TrainerBase
from omegaconf import DictConfig
from ..utils.config import get_config
from ..utils.metrics import AverageMeter


class TrainerECG(TrainerBase):
    """
    Trainer for ECG classification.
    Intended use here:
      - Single-label multi-class classification (AAMI3: 3 classes)
      - Criterion: CrossEntropyLoss
    """

    def __init__(self, config: DictConfig, device: torch.device, evaluation_strategy):
        super().__init__(config, device)
        self.evaluation_strategy = evaluation_strategy

        self.loss_type = str(get_config(config, "training.loss", "ce")).lower()
        self.num_classes = int(get_config(config, "model.num_classes", 1))
        self.is_multi_label = bool(get_config(config, "model.multi_label", False))

        self.main_metric = get_config(config, "evaluation.main_metric", "accuracy")
        self._best_value = float("-inf")

        # Optional: strict mode for AAMI3 (recommended)
        self.strict_multiclass = bool(get_config(config, "training.strict_multiclass", True))

    def _init_epoch_metrics(self) -> Dict[str, Any]:
        return {'loss': AverageMeter()}

    def _is_best_model(self, eval_stats: Dict[str, float]) -> bool:
        if eval_stats is None:
            return False
        val = eval_stats.get(self.main_metric, None)
        if val is None:
            return False
        if val > self._best_value:
            self._best_value = val
            self.best_metrics = dict(eval_stats)
            return True
        return False

    def _assert_multiclass_contract(self, logits: torch.Tensor, y: torch.Tensor):
        """
        Enforce the correct setup for single-label multi-class classification.
        Prevents silent misuse of BCE which can destroy minority-class learning.
        """
        assert logits.ndim == 2, f"logits should be [B,C], got {tuple(logits.shape)}"
        assert logits.shape[1] == self.num_classes, (
            f"logits C != num_classes: {logits.shape[1]} vs {self.num_classes}"
        )
        assert y.ndim == 1, f"y should be [B] class indices, got {tuple(y.shape)}"
        assert y.dtype in (torch.int64, torch.long), f"y dtype must be long, got {y.dtype}"
        # Optional range check (cheap)
        if y.numel() > 0:
            y_min = int(y.min().item())
            y_max = int(y.max().item())
            assert 0 <= y_min and y_max < self.num_classes, (
                f"y out of range: min={y_min}, max={y_max}, num_classes={self.num_classes}"
            )

    def _assert_bce_contract(self, logits: torch.Tensor, y: torch.Tensor):
        assert logits.ndim == 2, f"logits should be [B,C], got {tuple(logits.shape)}"
        assert logits.shape[1] == self.num_classes, (
            f"logits C != num_classes: {logits.shape[1]} vs {self.num_classes}"
        )
        assert y.dtype.is_floating_point, f"BCE expects float targets, got {y.dtype}"

        if self.num_classes == 1:
            assert y.ndim == 2 and y.shape[1] == 1, f"binary BCE expects y [B,1], got {tuple(y.shape)}"
        else:
            assert y.ndim == 2 and y.shape[1] == self.num_classes, (
                f"multi-label BCE expects y [B,{self.num_classes}], got {tuple(y.shape)}"
            )

    def run_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.optimizer.zero_grad()

        x = batch["signal"].to(self.device)      # [B, C, L]
        y = batch["label"].to(self.device)       # expected [B] with class indices {0..C-1}

        rr = batch.get("rr_feat", None)
        if rr is not None:
            rr = rr.to(self.device)

        try:
            logits = self.model(x, rr_feat=rr) if rr is not None else self.model(x)
        except TypeError:
            logits = self.model(x)

        assert self.criterion is not None, "Criterion not set. Call trainer.setup() first."

        # --------- FIX: enforce multiclass CE unless explicitly multi-label/binary ----------
        is_intended_multiclass = (self.num_classes > 1) and (not self.is_multi_label)

        if self.strict_multiclass and is_intended_multiclass:
            # Force CrossEntropy behavior
            if y.ndim == 2:
                # allow one-hot -> indices
                y = torch.argmax(y, dim=1)
            y = y.long()
            self._assert_multiclass_contract(logits, y)

            # If someone configured BCE by mistake, hard fail early:
            if isinstance(self.criterion, nn.BCEWithLogitsLoss):
                raise RuntimeError(
                    "Detected BCE configuration in strict multiclass mode. "
                    "For single-label multiclass, use CrossEntropyLoss."
                )

            loss = self.criterion(logits, y)

        else:
            # Keep your previous generic handling for other tasks
            use_bce = (
                isinstance(self.criterion, nn.BCEWithLogitsLoss) or
                self.loss_type == "bce" or
                self.num_classes == 1 or
                self.is_multi_label
            )

            if use_bce:
                y = y.float()
                if self.num_classes == 1 and y.ndim == 1:
                    y = y.unsqueeze(1)
                self._assert_bce_contract(logits, y)
            else:
                if y.ndim == 2:
                    y = torch.argmax(y, dim=1)
                y = y.long()

            loss = self.criterion(logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {"loss": float(loss.item())}