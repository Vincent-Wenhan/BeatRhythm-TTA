#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd
import wfdb
from wfdb import processing
from multiprocessing import Pool, cpu_count

def pick_best_lead(ecg: np.ndarray) -> int:
    """
    ecg: (C, T)
    pick lead with highest derivative energy
    """
    if ecg.ndim == 1:
        return 0
    d = np.diff(ecg, axis=1)
    score = (d ** 2).mean(axis=1)
    return int(np.argmax(score))

def detect_rpeaks_xqrs(sig_1d: np.ndarray, fs: int) -> np.ndarray:
    x = sig_1d.astype(np.float64)

    # robust centering + scaling
    x = x - np.median(x)
    mad = np.median(np.abs(x)) + 1e-8
    x = x / mad

    r = processing.xqrs_detect(sig=x, fs=fs)
    r = np.asarray(r, dtype=np.int64)
    r = r[(r >= 0) & (r < len(x))]
    r = np.unique(r)
    return r

def qc_rpeaks(r: np.ndarray, fs: int, T: int,
             min_beats: int = 3,
             hr_min: float = 30.0,
             hr_max: float = 220.0) -> np.ndarray:
    """
    simple sanity check; return empty if fails
    """
    if r is None or len(r) < min_beats:
        return np.zeros((0,), dtype=np.int64)
    rr = np.diff(r) / float(fs)  # seconds
    if rr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    hr = 60.0 / (np.median(rr) + 1e-8)
    if not (hr_min <= hr <= hr_max):
        return np.zeros((0,), dtype=np.int64)
    r = r[(r >= 0) & (r < T)]
    return r.astype(np.int64)

def read_signal_from_wfdb(record_base: str) -> tuple[np.ndarray, int]:
    """
    record_base: WFDB base path without extension, e.g. /path/100
    returns: signal (T,C) float, fs
    """
    rec = wfdb.rdrecord(record_base)
    sig = rec.p_signal if rec.p_signal is not None else rec.d_signal.astype(np.float32)
    fs = int(rec.fs)
    return sig, fs  # (T,C)

def _resample_ecg(ecg: np.ndarray, fs0: int, fs1: int) -> np.ndarray:
    """
    ecg: (C, T) float
    return: (C, T1) resampled
    """
    if fs0 == fs1:
        return ecg
    C, T = ecg.shape
    outs = []
    for c in range(C):
        y, _ = processing.resample_sig(ecg[c], fs=fs0, fs_target=fs1)
        outs.append(y.astype(np.float32, copy=False))
    ecg1 = np.stack(outs, axis=0)
    return ecg1

def _worker(args):
    rec_base, fs_override, lead = args
    try:
        sig, fs0 = read_signal_from_wfdb(rec_base)
        # sig: (T,C) -> (C,T)
        if sig.ndim == 1:
            ecg = sig[None, :]
        else:
            ecg = sig.T

        fs = fs0
        if fs_override > 0 and int(fs_override) != int(fs0):
            fs = int(fs_override)
            ecg = _resample_ecg(ecg, fs0=int(fs0), fs1=fs)

        # choose lead AFTER resample (so scoring matches what you detect on)
        if lead == "auto":
            li = pick_best_lead(ecg)
        else:
            li = int(lead)

        r = detect_rpeaks_xqrs(ecg[li], fs)
        r = qc_rpeaks(r, fs=fs, T=ecg.shape[1])
        return rec_base, r
    except Exception:
        return rec_base, np.zeros((0,), dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True, help="CSV containing a 'record' column (WFDB base path)")
    ap.add_argument("--out", type=str, required=True, help="output npz path, e.g. rpeaks_csn.npz")
    ap.add_argument("--fs", type=int, default=0, help="override fs if your loader uses fixed fs (0=use wfdb record fs)")
    ap.add_argument("--lead", type=str, default="1", help="lead index or 'auto'")
    ap.add_argument("--max_n", type=int, default=0, help="limit number of records for quick test")
    ap.add_argument("--workers", type=int, default=0, help="number of workers for parallel processing")
    ap.add_argument("--chunksize", type=int, default=100, help="chunksize for parallel processing")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    assert "record" in df.columns, "CSV must contain 'record' column"
    records = df["record"].astype(str).drop_duplicates().tolist()
    if args.max_n > 0:
        records = records[:args.max_n]

    rmap = {}
    fail = 0

    n_workers = args.workers
    if n_workers <= 0:
        n_workers = max(1, cpu_count() - 1)

    jobs = [(r, args.fs, args.lead) for r in records]

    results = []
    if n_workers == 1:
        for j in jobs:
            results.append(_worker(j))
    else:
        with Pool(processes=n_workers) as pool:
            for out in pool.imap_unordered(_worker, jobs, chunksize=args.chunksize):
                results.append(out)

    recs = np.array([r for r, _ in results], dtype=object)
    rps  = np.array([p for _, p in results], dtype=object)

    # save npz
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, records=recs, rpeaks=rps)
    n_fail = int(np.sum([p.size == 0 for p in rps]))
    print(f"Saved: {args.out} | total={len(records)} fail={n_fail} workers={n_workers}")

if __name__ == "__main__":
    main()
