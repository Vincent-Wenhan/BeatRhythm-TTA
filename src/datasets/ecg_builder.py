# src/datasets/ecg_builder.py
from __future__ import annotations
import os
import ast
import pandas as pd
import numpy as np
from omegaconf import DictConfig
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from ..registry import register_dataset_builder
from .ecg_transforms import build_ecg_transforms

# Import specific dataset implementations
from .ecg import (
    ECGBaseDataset,
    PTBXLDataset,
    CPSC2018Dataset,
    G12ECDataset,
    ecg_collate_fn,
)

# Setup logging
try:
    from ..utils.logger import get_logger
except ImportError:
    import logging
    def get_logger(): return logging.getLogger("ECGBuilder")

@register_dataset_builder("ecg")
class ECGBuilder:
    """
    Unified ECG Dataset Builder.
    Parses config, loads CSV metadata, handles label mapping (e.g., binary),
    and builds DataLoaders.
    """

    DATASET_MAP = {
        "ptbxl": PTBXLDataset,
        "cpsc": CPSC2018Dataset,
        "csn": CSNDataset,
        "g12ec": G12ECDataset,
        "mitbih-db": MITBIHDBDataset,
        "afdb": AFDBDataset,
        "ltafdb": LTAFDBDataset,
    }

    def __init__(self, config: DictConfig):
        self.cfg = config
        dcfg = config.dataset
        self.logger = get_logger()

        self.name = dcfg.name.lower()
        if self.name not in self.DATASET_MAP:
            raise ValueError(f"ECGBuilder: unknown dataset {self.name}")

        self.root = dcfg.root
        self.csv_dir = dcfg.get("csv_dir", self.root)
        self.train_csv = dcfg.get("train_csv", None)
        self.val_csv = dcfg.get("val_csv", None)
        self.test_csv = dcfg.get("test_csv", None)
        if self.train_csv is None or self.val_csv is None or self.test_csv is None:
            raise ValueError("dataset config must contain train_csv, val_csv, test_csv")
        self.file_col = dcfg.file_col
        self.label_col = dcfg.label_col
        self.task = dcfg.get("task", "cls")

        self.binary_cfg = dcfg.get("binary", {})
        self.binary_enabled = bool(self.binary_cfg.get("enabled", False))
        self.normal_labels = set(self.binary_cfg.get("normal_labels", []))
        self.abnormal_labels = set(self.binary_cfg.get("abnormal_labels", []))

    def _csv_path(self, split: str) -> str:
        if split == "train":
            fname = self.train_csv
        elif split == "val":
            fname = self.val_csv
        elif split in ("test", "all"):
            fname = self.test_csv
        else:
            raise ValueError(f"Unknown split: {split}")

        path = os.path.join(self.csv_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV not found for split={split}: {path}")
        return path

    def _parse_label(self, label):
        """
        Keep it robust:
        - int/float: keep
        - string: try int; else try literal_eval for list/dict
        """
        if isinstance(label, str):
            s = label.strip()

            # try int
            try:
                return int(s)
            except Exception:
                pass

            # try list/dict literal
            if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
                try:
                    return ast.literal_eval(s)
                except Exception:
                    return label

        return label

    def _to_binary(self, label):
        """Map raw labels to 0 (Normal) or 1 (Abnormal)."""
        if not self.binary_enabled:
            return label

        label = self._parse_label(label)

        # dict -> keys
        if isinstance(label, dict):
            lbl_set = set(label.keys())
        elif isinstance(label, (list, tuple, set, np.ndarray)):
            lbl_set = set(label)
        else:
            lbl_set = {label}

        # abnormal rules
        if self.abnormal_labels:
            if "__rest__" in self.abnormal_labels:
                if lbl_set & self.normal_labels:
                    return 0
                return 1
            if lbl_set & self.abnormal_labels:
                return 1

        # normal rules
        if lbl_set & self.normal_labels:
            return 0

        return 1

    def _load_split_meta(self, split: str):
        csv_path = self._csv_path(split)
        meta = pd.read_csv(csv_path)

        if self.file_col not in meta.columns:
            raise ValueError(f"file_col '{self.file_col}' not in CSV columns: {list(meta.columns)}")
        if self.label_col not in meta.columns:
            raise ValueError(f"label_col '{self.label_col}' not in CSV columns: {list(meta.columns)}")

        # file list
        file_list = meta[self.file_col].astype(str).tolist()

        # labels
        raw_labels = meta[self.label_col].tolist()
        labels = {}
        for f, lab in zip(file_list, raw_labels):
            lab = self._parse_label(lab)
            lab = self._to_binary(lab)
            labels[f] = lab

        # meta keep (for beat-level future use)
        return file_list, labels, meta

    def get_dataset(self, split="train") -> Dataset:
        # Build transforms based on split
        tcfg = self.cfg.training.data.get("transforms", {})
        transform = build_ecg_transforms(
            is_train=(split == "train"),
            **tcfg
        )
        
        file_list, labels, self.meta = self._load_split_meta(split)

        DSClass = self.DATASET_MAP[self.name]
        if issubclass(DSClass, ECGWindowDataset):
            return DSClass(
                root=self.root,
                meta_df=self.meta,
                file_col=self.file_col,
                label_col=self.label_col,
                start_col="start",
                end_col="end",
                ch_col="channel_idx",
                channels=self.cfg.dataset.get("channels", None),
                transform=transform,
                target_length=self.cfg.dataset.get("target_length", 3840),
                resample_rate=self.cfg.dataset.get("resample_rate", 128),
                rpeaks_path=self.cfg.dataset.get("rpeaks_path", None),
            )
        
        return DSClass(
            root=self.root,
            file_list=file_list,
            labels=labels,
            transform=transform,
            target_length=self.cfg.dataset.get("target_length", 4096),
            resample_rate=self.cfg.dataset.get("resample_rate", 500),
            rpeaks_path=self.cfg.dataset.get("rpeaks_path", None),
        )

    def get_loader(self, split, dataset=None):
        if dataset is None:
            dataset = self.get_dataset(split)

        is_train = (split == "train")
        
        # Use evaluation config for test/val splits
        if is_train:
            bs = self.cfg.training.batch_size
            nw = self.cfg.training.num_workers
        else:
            bs = self.cfg.evaluation.batch_size
            nw = self.cfg.evaluation.num_workers

        if is_train and self.cfg.training.get("use_weighted_sampler", False):
            # Collect labels for all samples in dataset
            # Assumes dataset.labels maps filename -> label (int)
            if hasattr(dataset, "df") and dataset.df is not None:
                labels = dataset.df[self.label_col].astype(int).to_numpy()
            else:
                csv_path = self._csv_path(split)
                labels = pd.read_csv(csv_path)[self.label_col].astype(int).to_numpy()

            # Count samples per class
            n_cls = int(labels.max()) + 1
            class_counts = np.bincount(labels, minlength=n_cls)
            class_counts[class_counts == 0] = 1  # avoid div by zero
            
            # Inverse frequency as class weight
            class_weights = 1.0 / class_counts

            # Weight per sample
            sample_weights = torch.as_tensor(class_weights[labels], dtype=torch.double)
            
            sampler_cfg = self.cfg.training.get("sampler", {})
            num_samples = int(sampler_cfg.get("num_samples", len(sample_weights)))
            replacement = bool(sampler_cfg.get("replacement", True))

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=num_samples,
                replacement=replacement,
            )
            shuffle = False

            self.logger.info(
                f"[Sampler] Using WeightedRandomSampler | class_counts={class_counts.tolist()}"
            )

        else:
            sampler = None
            shuffle = is_train

        return DataLoader(
            dataset,
            batch_size=bs,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=nw,
            pin_memory=True,
            drop_last=is_train,
            collate_fn=ecg_collate_fn,  
        )