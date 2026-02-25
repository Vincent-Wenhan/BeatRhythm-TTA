# src/evaluation/run_test.py
from __future__ import annotations

import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from copy import deepcopy

import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, average_precision_score

from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig

from src.core.experiment_manager import ExperimentManager
from src.utils.metrics import evaluate_cls
from src.method.factory import build_adapter
from src.method.utils import get_method_name  


log = logging.getLogger(__name__)

# Helpers
def _is_multilabel(cfg):
    try:
        if bool(getattr(cfg.task, "is_multilabel", False)):
            return True
        return str(getattr(cfg.task, "type", "")).lower() == "multilabel"
    except Exception:
        return False

def get_class_names(cfg: DictConfig, y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> List[str]:
    # 1) Prefer explicit config
    if hasattr(cfg, "task") and hasattr(cfg.task, "class_names") and cfg.task.class_names:
        return list(cfg.task.class_names)
    if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "class_names") and cfg.dataset.class_names:
        return list(cfg.dataset.class_names)

    # 2) Fallback by task name
    t = str(getattr(cfg.task, "name", ""))
    if t == "cls_6class":
        return ["AF", "IAVB", "LBBB", "RBBB", "PAC", "NSR"]
    if t == "af_rhythm":
        return ["Normal", "AF"]

    # 3) Last resort: infer C
    C = int(np.max(np.concatenate([y_true, y_pred])) + 1) if y_true.size else 0
    if probs.ndim == 2 and probs.shape[1] > 1:
        C = int(probs.shape[1])
    else:
        C = int(np.max(np.concatenate([y_true.reshape(-1), y_pred.reshape(-1)])) + 1) if y_true.size else 0
    return [f"class_{i}" for i in range(C)]

def _match_channels_to_model(x: torch.Tensor, model: torch.nn.Module, cfg: DictConfig) -> torch.Tensor:
    """
    Ensure x is (B, C, T) and C matches model expected in_channels when possible.
    """
    if x.ndim == 2:
        x = x.unsqueeze(1)
    if x.ndim != 3:
        raise ValueError(f"Unexpected signal shape: {tuple(x.shape)}")

    exp_c = None
    if hasattr(model, "conv1") and hasattr(model.conv1, "in_channels"):
        exp_c = int(model.conv1.in_channels)
    elif "model" in cfg and "in_channels" in cfg.model:
        exp_c = int(cfg.model.in_channels)

    if exp_c is None:
        return x

    cur_c = int(x.shape[1])
    if cur_c < exp_c:
        if cur_c == 1:
            x = x.repeat(1, exp_c, 1)
        else:
            pad = x[:, -1:, :].repeat(1, exp_c - cur_c, 1)
            x = torch.cat([x, pad], dim=1)
    elif cur_c > exp_c:
        x = x[:, :exp_c, :]

    return x

def _slice_batch(batch: Dict[str, Any], i: int) -> Dict[str, Any]:
    """
    Slice a collated batch (B,...) into a single-sample batch (1,...).
    """
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            if v.ndim >= 1 and v.shape[0] > i:
                out[k] = v[i:i + 1]
            else:
                out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [v[i]] if len(v) > i else list(v)
        else:
            out[k] = v
    return out

def _get_records_from_batch(batch: Dict[str, Any], B: int) -> List[str]:
    r = batch.get("record", None)
    if r is None:
        return [""] * B
    if isinstance(r, (list, tuple)):
        return [str(x) for x in r[:B]]
    if torch.is_tensor(r):
        rr = r[:B].detach().cpu().tolist()
        return [str(x) for x in rr]
    return [str(r)] * B

def evaluate_multilabel(
    y_true: np.ndarray,          # (N,C) {0,1}
    y_prob: np.ndarray,          # (N,C) [0,1]
    class_names: List[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_true = y_true.astype(int)
    y_prob = y_prob.astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float((y_true == y_pred).all(axis=1).mean())

    f1_micro = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_per_class_vals = f1_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = {c: float(v) for c, v in zip(class_names, f1_per_class_vals)}

    auc_per_class: Dict[str, float] = {}
    auprc_per_class: Dict[str, float] = {}
    aucs, aps = [], []

    for i, cname in enumerate(class_names):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        if len(np.unique(yt)) < 2:
            auc_per_class[cname] = float("nan")
            auprc_per_class[cname] = float("nan")
            continue
        try:
            auc_i = float(roc_auc_score(yt, yp))
        except Exception:
            auc_i = float("nan")
        try:
            ap_i = float(average_precision_score(yt, yp))
        except Exception:
            ap_i = float("nan")

        auc_per_class[cname] = auc_i
        auprc_per_class[cname] = ap_i
        if not np.isnan(auc_i):
            aucs.append(auc_i)
        if not np.isnan(ap_i):
            aps.append(ap_i)

    auc_macro = float(np.mean(aucs)) if len(aucs) else float("nan")
    auprc_macro = float(np.mean(aps)) if len(aps) else float("nan")

    sens_per_class: Dict[str, float] = {}
    spec_per_class: Dict[str, float] = {}
    for i, cname in enumerate(class_names):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        tp = int(((yt == 1) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        sens = tp / (tp + fn + 1e-12)
        spec = tn / (tn + fp + 1e-12)
        sens_per_class[cname] = float(sens)
        spec_per_class[cname] = float(spec)

    bal_accs = [0.5 * (sens_per_class[c] + spec_per_class[c]) for c in class_names]
    cwacc = float(np.mean(bal_accs)) if bal_accs else float("nan")

    return {
        "accuracy": acc,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "f1_per_class": f1_per_class,
        "auc_macro": auc_macro,
        "auc_per_class": auc_per_class,
        "auprc_macro": auprc_macro,
        "auprc_per_class": auprc_per_class,
        "sensitivity_per_class": sens_per_class,
        "specificity_per_class": spec_per_class,
        "cwacc": cwacc,
    }

def _collect_outputs(
    *,
    multilabel: bool,
    logits: torch.Tensor,   # (B,C) or (B,1)
    y: torch.Tensor,        # (B,) or (B,C)
    records: List[str],
    buffers: Dict[str, Any],
    threshold: float = 0.5, 
) -> None:
    logits = logits.detach()
    B = int(logits.shape[0])

    if multilabel:
        if y.ndim != 2:
            raise ValueError(f"[Multilabel] Expected y to be (B,C), got {tuple(y.shape)}")
        probs = torch.sigmoid(logits)  # (B,C)
        y_np = (y.detach().cpu().numpy() > 0.5).astype(int)  # (B,C)

        buffers["probs"].append(probs.detach().cpu().numpy())
        buffers["labels"].append(y_np)
        buffers["records"].extend(records[:B])
        return
    
    # single-label
    if logits.ndim == 2 and logits.shape[1] == 1:
        p1 = torch.sigmoid(logits).squeeze(1)
        probs = torch.stack([1.0 - p1, p1], dim=1)
        preds = (p1 > threshold).long()
    else:
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
    
    y_np = y.detach().cpu().numpy()
    if y_np.ndim == 2 and y_np.shape[1] > 1:
        y_np = np.argmax(y_np, axis=1)
    else:
        y_np = y_np.reshape(-1)
    
    buffers["probs"].extend(probs.detach().cpu().numpy())
    buffers["preds"].extend(preds.detach().cpu().numpy().reshape(-1))
    buffers["labels"].extend(y_np)
    buffers["records"].extend(records[:B])
        

def _finalize_and_save(
    *,
    cfg: DictConfig,
    ckpt_path: str,
    output_dir: str,
    multilabel: bool,
    buffers: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    meta = {
        "source_model_path": ckpt_path,
        "source_domain": cfg.get("name_source", cfg.dataset.name),
        "target_dataset": cfg.dataset.name,
        "task": cfg.task.name,
        "multi_label": bool(multilabel),
    }
    if extra_meta:
        meta.update(extra_meta)

    records: List[str] = buffers["records"]

    # ---------- Multi-label ----------
    if multilabel:
        probs_array = np.concatenate(buffers["probs"], axis=0)  # (N,C)
        y_true = np.concatenate(buffers["labels"], axis=0)      # (N,C)

        class_names = get_class_names(cfg, y_true, y_true, probs_array)
        thr = float(getattr(getattr(cfg, "task", None), "threshold", 0.5))

        metrics = evaluate_multilabel(
            y_true=y_true, y_prob=probs_array, class_names=class_names, threshold=thr
        )

        metrics.update(meta)
        metrics.update({
            "num_classes": len(class_names),
            "class_names": class_names,
            "threshold": thr,
        })

        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4)

        y_pred_ml = (probs_array >= thr).astype(int)
        df = pd.DataFrame({"record": records[:y_true.shape[0]]})
        for i, cname in enumerate(class_names):
            df[f"y_true_{cname}"] = y_true[:, i]
            df[f"y_pred_{cname}"] = y_pred_ml[:, i]
            df[f"prob_{cname}"] = probs_array[:, i]
        df.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)

        pd.DataFrame([{
            "class": cname,
            "f1": metrics["f1_per_class"][cname],
            "auc": metrics["auc_per_class"][cname],
            "auprc": metrics["auprc_per_class"][cname],
            "sensitivity": metrics["sensitivity_per_class"][cname],
            "specificity": metrics["specificity_per_class"][cname],
        } for cname in class_names]).to_csv(os.path.join(output_dir, "per_class_metrics.csv"), index=False)

        log.info("FINAL artifacts saved successfully (Multi-label).")
        return metrics

    # ---------- Single-label ----------
    y_pred = np.asarray(buffers["preds"]).astype(int).reshape(-1)
    y_true = np.asarray(buffers["labels"]).astype(int).reshape(-1)
    probs_array = np.asarray(buffers["probs"])

    class_names = get_class_names(cfg, y_true, y_pred, probs_array)
    metrics = evaluate_cls(y_true=y_true, y_pred=y_pred, y_prob=probs_array, class_names=class_names)

    metrics.update(meta)
    metrics.update({
        "num_classes": len(class_names),
        "class_names": class_names,
    })

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("Ground Truth")
    plt.title(
        f"Confusion Matrix\nSource: {cfg.get('name_source', cfg.dataset.name).upper()} -> "
        f"Target: {cfg.dataset.name.upper()}"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    if len(class_names) == 2:
        confidence = probs_array[:, 1] if (probs_array.ndim == 2 and probs_array.shape[1] == 2) else probs_array.reshape(-1)
    else:
        confidence = probs_array.max(axis=1)

    pd.DataFrame({
        "record": records[:len(y_true)],
        "y_true": y_true,
        "y_pred": y_pred,
        "confidence": confidence,
        "is_correct": (y_true == y_pred),
    }).to_csv(os.path.join(output_dir, "predictions.csv"), index=False)

    pd.DataFrame([{
        "class": cname,
        "f1": metrics["f1_per_class"][cname],
        "auc": metrics["auc_per_class"][cname],
        "sensitivity": metrics["sensitivity_per_class"][cname],
        "specificity": metrics["specificity_per_class"][cname],
    } for cname in class_names]).to_csv(os.path.join(output_dir, "per_class_metrics.csv"), index=False)

    log.info("FINAL artifacts saved successfully (Single-label).")
    return metrics


def _print_final_metrics(metrics: Dict[str, Any], multilabel: bool) -> None:
    if multilabel:
        log.info(
            "[FINAL] "
            f"SubsetAcc={metrics.get('accuracy', float('nan')):.4f}, "
            f"F1(macro)={metrics.get('f1_macro', float('nan')):.4f}, "
            f"F1(micro)={metrics.get('f1_micro', float('nan')):.4f}, "
            f"AUC(macro)={metrics.get('auc_macro', float('nan')):.4f}, "
            f"AUPRC(macro)={metrics.get('auprc_macro', float('nan')):.4f}, "
            f"BWAcc(cwacc)={metrics.get('cwacc', float('nan')):.4f}"
        )
    else:
        log.info(
            "[FINAL] "
            f"Acc={metrics.get('accuracy', float('nan')):.4f}, "
            f"F1(macro)={metrics.get('f1_macro', float('nan')):.4f}, "
            f"AUC(macro)={metrics.get('auc_macro', float('nan')):.4f}, "
            f"AUPRC(macro)={metrics.get('auprc_macro', float('nan')):.4f}, "
            f"CWAcc={metrics.get('cwacc', float('nan')):.4f}"
        )
        

# Main runner
def run_test(cfg: DictConfig) -> None:
    """
    Workflow:
      - Load checkpoint
      - Build adapter
      - Offline dataset-level TTA (single pass) OR Online per-sample TTA
      - Save with shared finalize function
    """

    # 1) Path Auto-Matching Logic
    task_name = cfg.task.name
    source_models = cfg.source_models if "source_models" in cfg else None

    if source_models and task_name in source_models:
        cfg.task.checkpoint = source_models[task_name]
        log.info(f"[Auto-Match] Using {task_name} checkpoint: {cfg.task.checkpoint}")
    elif not source_models:
        log.warning("Could not find 'source_models' in configuration!")
    else:
        log.warning(f"Found 'source_models', but missing task '{task_name}' !")

    # 2) Initialization
    manager = ExperimentManager(cfg)
    log.info(f"Loading Target Dataset: {cfg.dataset.name}")

    manager.setup_data(mode="test")
    manager.setup_model()

    # 3) Load Weights
    ckpt_path = cfg.task.checkpoint
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    log.info(f"Loading weights from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=manager.device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint.get("model", checkpoint)))
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    manager.model.load_state_dict(state_dict, strict=True)
    log.info("Model weights loaded successfully.")

    # 4) Build TTA Adapter
    adapter = build_adapter(cfg, manager.model, manager.device)
    method_name = get_method_name(cfg)

    episodic = bool(getattr(getattr(cfg, "method", None), "episodic", True))
    reset_scope = str(getattr(getattr(cfg, "method", None), "reset_scope", "sample")).lower()

    update_unit = str(getattr(getattr(cfg, "method", None), "update_unit", "dataset")).lower()  # dataset|sample
    online_k = int(getattr(getattr(cfg, "method", None), "online_k", 1))
    online_k = max(1, int(getattr(getattr(cfg, "method", None), "online_k", 1)))

    multilabel = _is_multilabel(cfg)
    device = manager.device
    thr = float(getattr(getattr(cfg, "task", None), "threshold", 0.5))

    log.info(
        f"[TTA] method={method_name} requires_grad={getattr(adapter, 'requires_grad', False)} "
        f"| update_unit={update_unit} | episodic={episodic} reset_scope={reset_scope} "
        f"| multi_label={multilabel} | online_k={online_k}"
    )

    # buffers
    buffers: Dict[str, Any] = {"records": [], "probs": [], "labels": []}
    if not multilabel:
        buffers["preds"] = []

    # snapshot for robust episodic reset
    init_model_state = deepcopy(manager.model.state_dict())

    def _reset_to_init() -> None:
        manager.model.load_state_dict(init_model_state, strict=True)
        if hasattr(adapter, "reset"):
            try:
                adapter.reset()
            except Exception as e:
                log.warning(f"[TTA] adapter.reset() failed: {e}")


    # Online: per-sample
    if update_unit == "sample":
        manager.model.eval()

        for batch in tqdm(manager.test_loader, desc="OnlineTTA (per-sample)"):
            if batch is None or "signal" not in batch or "label" not in batch:
                continue

            x_all = batch["signal"].to(device)
            x_all = _match_channels_to_model(x_all, manager.model, cfg)
            B = int(x_all.shape[0])

            for i in range(B):
                batch_i = _slice_batch(batch, i)

                x = batch_i["signal"].to(device)
                y = batch_i["label"].to(device)
                x = _match_channels_to_model(x, manager.model, cfg)

                # episodic reset per sample
                if episodic and reset_scope in ("sample", "patient", "batch", "per_sample", "per_patient"):
                    _reset_to_init()

                # adapt k times on this sample
                if hasattr(adapter, "set_batch"):
                    adapter.set_batch(batch_i)
                if hasattr(adapter, "adapt"):
                    adapter.adapt = True

                for _ in range(online_k):
                    with torch.set_grad_enabled(getattr(adapter, "requires_grad", False)):
                        _ = adapter(x)

                # eval this sample using UPDATED model
                if hasattr(adapter, "adapt"):
                    adapter.adapt = False
                with torch.no_grad():
                    logits = adapter(x)
                if logits.ndim == 1:
                    logits = logits.unsqueeze(1)

                recs = _get_records_from_batch(batch_i, B=1)
                _collect_outputs(
                    multilabel=multilabel,
                    logits=logits,
                    y=y,
                    records=recs,
                    buffers=buffers,
                    threshold=thr,
                )

        output_dir = HydraConfig.get().runtime.output_dir
        log.info(f"Saving FINAL results to: {output_dir}")
        extra = {
            "tta_method": method_name,
            "tta_update_unit": "sample",
            "tta_online_k": online_k,
            "tta_episodic": episodic,
            "tta_reset_scope": reset_scope,
        }

        metrics = _finalize_and_save(
            cfg=cfg,
            ckpt_path=ckpt_path,
            output_dir=output_dir,
            multilabel=multilabel,
            buffers=buffers,
            extra_meta=extra,
        )
        _print_final_metrics(metrics, multilabel=multilabel)
        return

    # Offline: dataset-level
    if update_unit != "dataset":
        raise ValueError(f"Unknown cfg.method.update_unit={update_unit}, expected 'dataset' or 'sample'.")

    # optional reset once before offline adaptation
    if episodic and reset_scope in ("dataset", "all", "epoch"):
        _reset_to_init()

    # 1) adapt pass (no metrics)
    if hasattr(adapter, "adapt"):
        adapter.adapt = True
    manager.model.eval()
    log.info("[TTA] Offline dataset-level: adapt pass (no metrics / no saving outputs)...")

    for batch in tqdm(manager.test_loader, desc="TTA-Adapt (dataset)"):
        if batch is None or "signal" not in batch or "label" not in batch:
            continue

        x = batch["signal"].to(device)
        x = _match_channels_to_model(x, manager.model, cfg)

        if episodic and reset_scope in ("batch", "step"):
            _reset_to_init()
        if hasattr(adapter, "set_batch"):
            adapter.set_batch(batch)

        with torch.set_grad_enabled(getattr(adapter, "requires_grad", False)):
            _ = adapter(x)

    # 2) eval pass (frozen)
    if hasattr(adapter, "adapt"):
        adapter.adapt = False
    log.info("[TTA] Offline dataset-level: eval pass...")

    manager.model.eval()
    buffers = {"records": [], "probs": [], "labels": []}
    if not multilabel:
        buffers["preds"] = []

    for batch in tqdm(manager.test_loader, desc="Testing (dataset)"):
        if batch is None or "signal" not in batch or "label" not in batch:
            continue

        x = batch["signal"].to(device)
        y = batch["label"].to(device)
        x = _match_channels_to_model(x, manager.model, cfg)

        if hasattr(adapter, "set_batch"):
            adapter.set_batch(batch)

        with torch.no_grad():
            logits = adapter(x)
        if logits.ndim == 1:
            logits = logits.unsqueeze(1)

        B = int(x.shape[0])
        recs = _get_records_from_batch(batch, B)
        _collect_outputs(
            multilabel=multilabel,
            logits=logits,
            y=y,
            records=recs,
            buffers=buffers,
            threshold=thr,
        )

    output_dir = HydraConfig.get().runtime.output_dir
    log.info(f"Saving FINAL results to: {output_dir}")

    extra = {
        "tta_method": method_name,
        "tta_update_unit": "dataset",
        "tta_episodic": episodic,
        "tta_reset_scope": reset_scope,
    }

    metrics = _finalize_and_save(
        cfg=cfg,
        ckpt_path=ckpt_path,
        output_dir=output_dir,
        multilabel=multilabel,
        buffers=buffers,
        extra_meta=extra,
    )

    _print_final_metrics(metrics, multilabel=multilabel)