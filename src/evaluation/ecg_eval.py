# src/evaluation/ecg_eval.py
from __future__ import annotations
from typing import Dict, Optional

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from omegaconf import DictConfig
from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score
)

from ..registry import register_evaluation_strategy
from ..utils.config import get_config


@register_evaluation_strategy("ecg_cls")
class ECGClassificationEvaluationStrategy:
    """
    ECG Classification Evaluation Strategy
    --------------------------------------
    Metrics:
      - loss
      - accuracy (exact match for multi-label)
      - f1_macro, f1_micro
      - auc_macro, auc_micro
      - auprc_macro, auprc_micro
      - per-class metrics (optional)

    Config:
      model.multi_label: bool (Auto-detected)
      evaluation.ecg.return_per_class: bool (default False)
    """

    def __init__(self, config: Optional[DictConfig] = None):
        self.config = config or DictConfig({})

        # Eval specific config
        ev_cfg = get_config(self.config, "evaluation.ecg", DictConfig({}))
        self.return_per_class = bool(get_config(ev_cfg, "return_per_class", False))

        # Task type (match ExperimentManager.setup_criterion)
        task_type = str(get_config(self.config, "task.type", "multiclass")).lower()
        self.num_classes = int(get_config(self.config, "model.num_classes", 1))
        self.is_multi_label = (task_type == "multilabel")

        if task_type == "multiclass":
            self.loss_fn = nn.CrossEntropyLoss()
            self.activation = "softmax"

        elif task_type in ("binary", "multilabel"):
            # binary strongly recommended num_classes=1
            self.loss_fn = nn.BCEWithLogitsLoss()
            self.activation = "sigmoid"

            if task_type == "binary" and self.num_classes != 1:
                raise ValueError(
                    f"task.type=binary expects model.num_classes=1, got {self.num_classes}"
                )
        else:
            raise ValueError(f"Unknown task.type={task_type}. Use: multiclass | multilabel | binary")

    @torch.no_grad()
    def evaluate_epoch(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: torch.device
    ) -> Dict[str, float]:

        model.eval()
        model.to(device)

        all_labels = []
        all_probs = []
        all_preds = []

        total_loss = 0.0
        n_samples = 0

        pbar = tqdm(data_loader, desc="Evaluate ECG", leave=False)

        for batch in pbar:
            x = batch["signal"].to(device)
            y = batch["label"].to(device)

            rr = batch.get("rr_feat", None)
            if rr is not None:
                rr = rr.to(device)
            try:
                logits = model(x, rr_feat=rr) if rr is not None else model(x)
            except TypeError:
                logits = model(x)

            # --- 1. Compute Loss ---
            if self.activation == "sigmoid":
                # BCE requires float targets
                y_float = y.float()
                if self.num_classes == 1 and y_float.ndim == 1:
                    y_float = y_float.unsqueeze(1)
                loss = self.loss_fn(logits, y_float)
            else:
                # CE requires long class indices
                if y.ndim == 2:
                    y_ce = torch.argmax(y, dim=1)
                else:
                    y_ce = y
                loss = self.loss_fn(logits, y_ce.long())

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs

            # --- 2. Compute Probabilities & Predictions ---
            if self.activation == "sigmoid":
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
            else:
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

            # Move to CPU
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(y.cpu())

        # --- 3. Aggregate & Calculate Metrics ---
        probs = torch.cat(all_probs, dim=0).numpy()
        preds = torch.cat(all_preds, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()

        metrics = {}
        metrics["loss"] = float(total_loss / max(1, n_samples))

        # --- Accuracy ---
        # For multi-label, accuracy_score computes "Exact Match Ratio" (harsh)
        # For multi-class, it computes standard accuracy
        metrics["accuracy"] = accuracy_score(labels, preds)

        # --- F1 Score ---
        try:
            metrics["f1_macro"] = f1_score(labels, preds, average="macro", zero_division=0)
            metrics["f1_micro"] = f1_score(labels, preds, average="micro", zero_division=0)
        except Exception:
            metrics["f1_macro"] = -1.0

        # --- AUC & AUPRC ---
        try:
            if self.num_classes == 1:
                # Binary case
                # labels might be (N, 1) or (N,)
                lbl_flat = labels.ravel()
                prob_flat = probs.ravel()
                metrics["auc"] = roc_auc_score(lbl_flat, prob_flat)
                metrics["auprc"] = average_precision_score(lbl_flat, prob_flat)
            
            elif self.is_multi_label:
                # Multi-label case (labels are already one-hot/multi-hot)
                metrics["auc_macro"] = roc_auc_score(labels, probs, average="macro")
                metrics["auc_micro"] = roc_auc_score(labels, probs, average="micro")
                metrics["auprc_macro"] = average_precision_score(labels, probs, average="macro")
                metrics["auprc_micro"] = average_precision_score(labels, probs, average="micro")
            
            else:
                metrics["auc_macro"] = roc_auc_score(labels, probs, average="macro", multi_class="ovr")
                y_oh = np.eye(self.num_classes)[labels.astype(int)]
                metrics["auprc_macro"] = average_precision_score(y_oh, probs, average="macro")
                metrics["auprc_micro"] = average_precision_score(y_oh, probs, average="micro")


        except Exception as e:
            # Common error: only one class present in y_true
            # print(f"Metric calculation warning: {e}")
            pass

        # --- Per-Class Metrics ---
        if self.return_per_class and self.num_classes > 1:
            for c in range(self.num_classes):
                try:
                    if self.is_multi_label:
                        true_c = labels[:, c]
                        pred_c = preds[:, c]
                        prob_c = probs[:, c]
                    else:
                        # Multi-class: create binary mask for class c
                        true_c = (labels == c).astype(int)
                        pred_c = (preds == c).astype(int)
                        prob_c = probs[:, c]
                    
                    # Avoid calculation if class is missing in GT
                    if np.sum(true_c) > 0:
                        metrics[f"auc_class_{c}"] = roc_auc_score(true_c, prob_c)
                        metrics[f"f1_class_{c}"] = f1_score(true_c, pred_c, zero_division=0)
                    else:
                        metrics[f"auc_class_{c}"] = -1.0
                        metrics[f"f1_class_{c}"] = -1.0
                        
                except Exception:
                    pass

        return metrics