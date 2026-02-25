# src/datasets/ecg.py
from __future__ import annotations
import os
import wfdb
import numpy as np
import pandas as pd
import torch
import scipy.signal as ss
from typing import Optional, Callable, Dict, Any, List
from torch.utils.data import Dataset

# Setup logging
try:
    from ..utils.logger import get_logger
except ImportError:
    import logging
    def get_logger(): return logging.getLogger("ECGDataset")

def load_rpeaks_npz(npz_path: str) -> Optional[Dict[str, np.ndarray]]:
    """
    Robust loader:
    - supports {records: object[], rpeaks: object[]} format
    - supports legacy np.savez_compressed(out, **{record: arr}) format
    Returns dict: key(str) -> np.ndarray(int64)
    """
    if (not npz_path) or (not os.path.exists(npz_path)):
        return None
    data = np.load(npz_path, allow_pickle=True)

    # format A: records + rpeaks
    if "records" in data.files and "rpeaks" in data.files:
        recs = data["records"].tolist()
        rps = data["rpeaks"].tolist()
        return {str(r): np.asarray(p, dtype=np.int64) for r, p in zip(recs, rps)}

    # format B: keys are records
    out = {}
    for k in data.files:
        out[str(k)] = np.asarray(data[k], dtype=np.int64)
    return out


def pad_rpeaks_to_tensor(r_list: List[Any]) -> torch.Tensor:
    """
    r_list: list of (np.ndarray or torch.Tensor or list[int]) length B
    return: (B,K) LongTensor padded with -1
    """
    B = len(r_list)
    lens = []
    for r in r_list:
        if r is None:
            lens.append(0)
        else:
            lens.append(int(len(r)))
    K = max(lens) if lens else 0

    out = -torch.ones((B, K), dtype=torch.long)
    for i, r in enumerate(r_list):
        if r is None:
            continue
        if isinstance(r, torch.Tensor):
            rr = r.detach().cpu().long().view(-1)
        else:
            rr = torch.as_tensor(np.asarray(r, dtype=np.int64)).long().view(-1)
        if rr.numel() > 0:
            out[i, : rr.numel()] = rr
    return out

def ecg_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function.
    Stacks signals to (B, C, T) and handles variable label types.
    """
    # Filter out failed loads (None)
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None

    signal_list = [item["signal"] for item in batch]      
    label_list = [item["label"] for item in batch]        
    record_list = [item["record"] for item in batch]      
    
    # Stack signals
    ecg_tensor = torch.stack(signal_list, dim=0)
    
    # Handle labels based on type
    # 1. Tensors
    if all(isinstance(l, torch.Tensor) for l in label_list):
        label_tensor = torch.stack(label_list, dim=0)
    # 2. Numeric scalars (int/float)
    elif all(isinstance(l, (int, float, np.integer, np.floating)) for l in label_list):
        label_tensor = torch.tensor(label_list, dtype=torch.long)
    # 3. Lists/Arrays (Multi-label)
    elif all(isinstance(l, (list, np.ndarray)) for l in label_list):
        try:
            label_tensor = torch.tensor(np.array(label_list), dtype=torch.float32)
        except Exception:
            label_tensor = label_list # Fallback list
    else:
        label_tensor = label_list  # Fallback list

    # Handle RR features
    rr_list = [item.get("rr_feat", None) for item in batch]
    if all(r is None for r in rr_list):
        rr_tensor = None
    else:
        if any(r is None for r in rr_list):
            raise ValueError("Some samples have rr_feat but others do not. Check CSV/rr_cols.")
        rr_tensor = torch.stack(rr_list, dim=0)  # (B, F)

    # Handle r_peaks (variable length) -> pad to (B,K) with -1
    rpeaks_list = [item.get("r_peaks", None) for item in batch]
    if all(r is None for r in rpeaks_list):
        rpeaks_tensor = None
    else:
        # if missing, treat as empty (so batch won't crash)
        rpeaks_list = [np.zeros((0,), dtype=np.int64) if r is None else r for r in rpeaks_list]
        rpeaks_tensor = pad_rpeaks_to_tensor(rpeaks_list)

    out = {
        "signal": ecg_tensor,       # (B, C, T)
        "label": label_tensor,      
        "record": record_list       
    }
    if rr_tensor is not None:
        out["rr_feat"] = rr_tensor
    if rpeaks_tensor is not None:
        out["r_peaks"] = rpeaks_tensor
        
    return out

class ECGBaseDataset(Dataset):
    """
    Base Dataset class.
    Handles WFDB loading, resampling, and padding/cropping.
    """

    def __init__(
        self,
        root: str,
        file_list: list[str],
        labels: Dict[str, Any],
        transform: Optional[Callable] = None,
        target_length: int = 4096,
        resample_rate: int = 500,
        rpeaks_path: Optional[str] = None,
    ):
        super().__init__()
        self.logger = get_logger()
        self.root = root
        self.file_list = file_list
        self.labels = labels
        self.transform = transform
        self.target_length = target_length
        self.resample_rate = resample_rate
        self.rpeaks_path = rpeaks_path
        self.rpeaks_map = load_rpeaks_npz(rpeaks_path) if rpeaks_path else None
        if self.rpeaks_map is not None:
            self.logger.info(f"[{self.__class__.__name__}] Loaded r_peaks cache: {rpeaks_path}")

        self.logger.info(f"[{self.__class__.__name__}] Loaded {len(self.file_list)} records.")

    def _load_wfdb(self, rec_path: str):
        """Load WFDB record. Returns (C, T) array."""
        try:
            # rdrecord returns (T, C), transpose to (C, T)
            record = wfdb.rdrecord(rec_path)
            signal = record.p_signal.T 
            if not np.isfinite(signal).all():
                signal = np.nan_to_num(signal,nan=0.0, posinf=0.0, neginf=0.0)
            return signal, record.fs
        except Exception as e:
            raise RuntimeError(f"WFDB load failed: {rec_path} | {e}")

    @staticmethod
    def _resample(sig: np.ndarray, orig_fs: int, new_fs: int) -> np.ndarray:
        """Resample signal along time axis."""
        if orig_fs == new_fs:
            return sig
        
        ratio = new_fs / orig_fs
        new_len = int(sig.shape[1] * ratio)
        return ss.resample(sig, new_len, axis=1)

    def _pad_or_cut(self, sig: np.ndarray) -> np.ndarray:
        """Fix signal length to target_length."""
        C, T = sig.shape
        tgt = self.target_length
        
        if T == tgt: return sig
        
        if T > tgt:
            start = (T - tgt) // 2
            return sig[:, start:start+tgt]
        
        # Pad (zeros at end)
        pad = tgt - T
        return np.pad(sig, ((0, 0), (0, pad)), mode='constant', constant_values=0)

    def __getitem__(self, idx: int):
        rec = str(self.file_list[idx])
        
        # Construct WFDB base path (no extension)
        if os.path.isabs(rec):
            rec_path_no_ext = os.path.splitext(rec)[0]
        else:
            fpath = os.path.join(self.root, rec)
            rec_path_no_ext = os.path.splitext(fpath)[0]

        try:
            # 1. Load
            signal, fs = self._load_wfdb(rec_path_no_ext)

            # 2. Resample
            signal = self._resample(signal, fs, self.resample_rate)

            # 3. Pad/Cut
            signal = self._pad_or_cut(signal)

            # 4. To Tensor
            ecg = torch.tensor(signal, dtype=torch.float32)

            # 5. Transform
            if self.transform:
                ecg = self.transform(ecg)

            # 6. Label Processing
            lab = self.labels.get(rec, -1)

            # Convert string numerals if necessary
            if isinstance(lab, str):
                try:
                    lab = int(lab)
                except ValueError:
                    # Handle string list "[0, 1]"
                    if lab.startswith('[') and lab.endswith(']'):
                        try:
                            lab = list(map(float, lab.strip('[]').split(',')))
                        except: pass 
            
            # Convert to appropriate Tensor type
            if isinstance(lab, (list, np.ndarray, tuple)):
                lab = torch.tensor(lab, dtype=torch.float32) 
            elif isinstance(lab, (int, np.integer)):
                lab = torch.tensor(lab, dtype=torch.long)
            elif isinstance(lab, (float, np.floating)):
                lab = torch.tensor(lab, dtype=torch.float32)

            # 7. r_peaks (optional): map from full-record indices -> current input indices
            r_peaks = None
            if self.rpeaks_map is not None:
                # try several keys to match cache
                keys = []
                keys.append(rec)                                 # e.g. "xxx.hea" or relative path
                keys.append(os.path.splitext(rec)[0])             # without ext
                keys.append(rec_path_no_ext)                      # absolute no ext
                keys.append(os.path.relpath(rec_path_no_ext, self.root))  # relative no ext

                rp_full = None
                for k in keys:
                    if k in self.rpeaks_map:
                        rp_full = self.rpeaks_map[k]
                        break

                if rp_full is None:
                    r_peaks = np.zeros((0,), dtype=np.int64)
                else:
                    rp_full = np.asarray(rp_full, dtype=np.int64)

                    # rp_full is in ORIGINAL FS indices; convert to resampled indices
                    # note: you resampled to self.resample_rate, and then crop to target_length (first samples)
                    if fs != self.resample_rate:
                        scale = float(self.resample_rate) / float(fs)
                        rp = np.rint(rp_full * scale).astype(np.int64)
                    else:
                        rp = rp_full.copy()

                    # keep within the portion you actually feed (first target_length after resample)
                    rp = rp[(rp >= 0) & (rp < self.target_length)]
                    r_peaks = rp

            out = {
                "signal": ecg,  # (C, T)
                "label": lab,
                "record": rec
            }
            if r_peaks is not None:
                out["r_peaks"] = torch.tensor(r_peaks, dtype=torch.long)
            return out

        except Exception as e:
            self.logger.error(f"! Skipping corrupted record {rec}: {e}")
            return None

    def __len__(self):
        return len(self.file_list)


# Inherited classes (logic identical for now)
class PTBXLDataset(ECGBaseDataset): pass
class CPSC2018Dataset(ECGBaseDataset): pass
class G12ECDataset(ECGBaseDataset): pass