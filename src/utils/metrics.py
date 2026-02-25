"""
Classification metrics utilities (single-label: binary / multi-class).
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Literal

import os
import random
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * int(n)
        self.count += int(n)
        self.avg = self.sum / max(self.count, 1)


def set_random_seed(seed: int, mode: Literal["off", "practical", "strict"] = "practical") -> None:
    """
    Reproducibility presets:
      - off: maximize speed, allow nondeterminism
      - practical: deterministic cudnn, common stable setup
      - strict: strongest determinism
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if mode == "off":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return

    if mode == "practical":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return

    if mode == "strict":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True)
        return

    raise ValueError("mode must be 'off' | 'practical' | 'strict'")


def evaluate_cls(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Best-practice single-label classification evaluation (binary / multi-class).

    Metrics:
      - Accuracy
      - F1 Macro, F1 Micro, F1 per Class
      - AUC Macro, AUC Micro, AUC per Class (OVR)
      - AUPRC Macro, AUPRC Micro
      - AP Macro, AP Micro
      - sensitivity (macro + per-class), specificity (macro + per-class)
      - CWAcc (= mean sensitivity)
      - confusion_matrix
    """
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    y_prob = np.asarray(y_prob)

    # infer class count / names
    if class_names is None:
        C = int(np.max(np.concatenate([y_true, y_pred])) + 1) if y_true.size else 0
        class_names = [f"class_{i}" for i in range(C)]
    C = len(class_names)

    # normalize probabilities -> (N, C)
    if C == 2:
        # accept [N], [N,1], or [N,2]
        if y_prob.ndim == 2 and y_prob.shape[1] == 2:
            p1 = y_prob[:, 1]
        elif y_prob.ndim == 2 and y_prob.shape[1] == 1:
            p1 = y_prob[:, 0]
        else:
            p1 = y_prob.reshape(-1)
        y_prob = np.stack([1.0 - p1, p1], axis=1)
    else:
        if y_prob.ndim != 2 or y_prob.shape[1] != C:
            raise ValueError(f"Expected y_prob shape [N,{C}] for multi-class, got {y_prob.shape}")

    # accuracy & f1
    out: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }
    f1_pc = f1_score(y_true, y_pred, average=None, zero_division=0)
    out["f1_per_class"] = {class_names[i]: float(f1_pc[i]) for i in range(C)}

    # confusion matrix -> sensitivity/specificity
    cm = confusion_matrix(y_true, y_pred, labels=list(range(C)))
    N = int(cm.sum())

    sens, spec = [], []
    for k in range(C):
        tp = int(cm[k, k])
        fn = int(cm[k, :].sum() - tp)
        fp = int(cm[:, k].sum() - tp)
        tn = N - tp - fn - fp

        sens_k = tp / (tp + fn) if (tp + fn) else 0.0
        spec_k = tn / (tn + fp) if (tn + fp) else 0.0

        sens.append(float(sens_k))
        spec.append(float(spec_k))

    out["confusion_matrix"] = cm.tolist()
    out["sensitivity_per_class"] = {class_names[i]: sens[i] for i in range(C)}
    out["specificity_per_class"] = {class_names[i]: spec[i] for i in range(C)}
    out["sensitivity_macro"] = float(np.mean(sens)) if sens else 0.0
    out["specificity_macro"] = float(np.mean(spec)) if spec else 0.0
    out["cwacc"] = out["sensitivity_macro"]

    # AUC / AUPRC / AP
    Y = np.zeros((y_true.shape[0], C), dtype=np.int32)
    valid = (y_true >= 0) & (y_true < C)
    Y[np.arange(y_true.shape[0])[valid], y_true[valid]] = 1

    # per-class AUC (safe)
    auc_pc: List[float] = []
    for c in range(C):
        pos = float(Y[:, c].sum())
        if pos == 0.0 or pos == float(Y.shape[0]):
            auc_pc.append(np.nan)
        else:
            auc_pc.append(float(roc_auc_score(Y[:, c], y_prob[:, c])))

    if C == 2:
        try:
            out["auc_macro"] = float(roc_auc_score(Y[:, 1], y_prob[:, 1]))
        except Exception:
            out["auc_macro"] = 0.0
        out["auc_micro"] = out["auc_macro"]
    else:
        try:
            out["auc_macro"] = float(roc_auc_score(Y, y_prob, average="macro", multi_class="ovr"))
        except Exception:
            out["auc_macro"] = 0.0
        try:
            out["auc_micro"] = float(roc_auc_score(Y.ravel(), y_prob.ravel(), average="micro"))
        except Exception:
            out["auc_micro"] = 0.0
    out["auc_per_class"] = {class_names[i]: auc_pc[i] for i in range(C)}

    if C == 2:
        try:
            out["auprc_macro"] = float(average_precision_score(Y[:, 1], y_prob[:, 1]))
        except Exception:
            out["auprc_macro"] = 0.0
        out["auprc_micro"] = out["auprc_macro"]
    else:
        try:
            out["auprc_macro"] = float(average_precision_score(Y, y_prob, average="macro"))
        except Exception:
            out["auprc_macro"] = 0.0
        try:
            out["auprc_micro"] = float(average_precision_score(Y.ravel(), y_prob.ravel(), average="micro"))
        except Exception:
            out["auprc_micro"] = 0.0

    out["ap_macro"] = out["auprc_macro"]
    out["ap_micro"] = out["auprc_micro"]

    return out
