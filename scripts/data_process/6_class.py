#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import csv
import ast
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from skmultilearn.model_selection import iterative_train_test_split

# Shared-6 definition (ORDER MATTERS)
SHARED_LABELS = ["AF", "IAVB", "LBBB", "RBBB", "PAC", "NSR"]
LBL2IDX = {l: i for i, l in enumerate(SHARED_LABELS)}

# Merge rules (abbrev -> abbrev or None)
# - Keep only scored labels, but project them into shared6 space
# - Merge common synonyms/variants into shared labels
ABBR_MERGE = {
    # bundle branch variants -> RBBB
    "CRBBB": "RBBB",
    "IRBBB": "RBBB",

    # keep these if they appear, otherwise ignored by projection
    "SVPB": "PAC",

    # drop labels not in final space explicitly
    "VPB": None,   # (we removed PVC entirely)
    "PVC": None,   # safeguard
    "LPR": None,

    "NORM": "NSR",
    "1AVB": "IAVB",
    "I-AVB": "IAVB",
}

def y_to_string(y: List[int]) -> str:
    return "[" + ", ".join(str(int(v)) for v in y) + "]"

def parse_y(y_str: str) -> List[int]:
    return list(map(int, ast.literal_eval(str(y_str).strip())))

def safe_int(x: str, default: int = -1) -> int:
    try:
        return int(float(x))
    except Exception:
        return default

def norm_code(x) -> str:
    """Normalize mapping code cell into pure digits."""
    s = str(x).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    m = re.findall(r"\d+", s)
    return m[0] if m else ""

def extract_dx_codes_from_hea_text(txt: str) -> List[str]:
    """
    Robust extraction:
    - find line starting with '#Dx' (case-insensitive, allow spaces)
    - capture after ':' and extract digit sequences
    """
    dx_line = None
    for ln in txt.splitlines():
        s = ln.strip().lower()
        if s.startswith("#dx") or s.startswith("# dx"):
            dx_line = ln
            break
    if not dx_line:
        return []
    part = dx_line.split(":", 1)[1] if ":" in dx_line else ""
    return re.findall(r"\d+", part)

def load_shared_mapping_from_scored(csv_path: Path) -> Tuple[Dict[str, str], Dict[str, int]]:
    """
    Read dx_mapping_scored.csv and build:
      code2abbr: SNOMED -> shared abbr (after merge/projection)
      code2idx : SNOMED -> shared index
    """
    df = pd.read_csv(csv_path)

    cols = {c.strip().lower(): c for c in df.columns}
    if "snomed ct code" not in cols or "abbreviation" not in cols:
        raise ValueError(
            f"CSV must contain columns 'SNOMED CT Code' and 'Abbreviation'. Got {list(df.columns)}"
        )

    code_col = cols["snomed ct code"]
    abbr_col = cols["abbreviation"]

    df[code_col] = df[code_col].apply(norm_code)
    df[abbr_col] = df[abbr_col].astype(str).str.strip().str.upper()

    code2abbr: Dict[str, str] = {}

    for _, r in df.iterrows():
        code = r[code_col]
        abbr = r[abbr_col]
        if not code:
            continue

        abbr2 = ABBR_MERGE.get(abbr, abbr)
        if abbr2 is None:
            continue

        # project to shared6
        if abbr2 in LBL2IDX:
            code2abbr[code] = abbr2

    code2idx = {c: LBL2IDX[a] for c, a in code2abbr.items()}

    print(f"[INFO] Shared6 mapping codes loaded: {len(code2idx)}")
    cnt = {l: 0 for l in SHARED_LABELS}
    for _, a in code2abbr.items():
        cnt[a] += 1
    print("[INFO] codes per shared label:", cnt)

    return code2abbr, code2idx

@dataclass
class RecordRow:
    dataset: str
    record_id: str
    record: str
    hea_path: str
    mat_path: str
    n_leads: int
    fs: int
    n_samples: int
    age: str
    sex: str
    labels: str
    y: str

def parse_hea(hea: Path, dataset: str, code2idx: Dict[str, int]) -> Optional[RecordRow]:
    txt = hea.read_text(errors="ignore")
    lines = txt.splitlines()
    if not lines:
        return None

    head = lines[0].split()
    if len(head) < 4:
        return None

    record_id = head[0]
    n_leads = safe_int(head[1])
    fs = safe_int(head[2])
    n_samples = safe_int(head[3])

    age = "Unknown"
    sex = "Unknown"

    for ln in lines:
        ll = ln.strip().lower()
        if ll.startswith("#age") or ll.startswith("# age"):
            age = ln.split(":", 1)[1].strip() or "Unknown"
        elif ll.startswith("#sex") or ll.startswith("# sex"):
            sex = ln.split(":", 1)[1].strip() or "Unknown"

    # mat file
    mat_file = f"{record_id}.mat"
    if len(lines) > 1:
        sig0 = lines[1].split()
        if sig0 and sig0[0].lower().endswith(".mat"):
            mat_file = sig0[0]

    codes = extract_dx_codes_from_hea_text(txt)

    y = [0] * len(SHARED_LABELS)
    active = set()
    for c in codes:
        if c in code2idx:
            idx = code2idx[c]
            y[idx] = 1
            active.add(SHARED_LABELS[idx])

    if sum(y) == 0:
        return None

    return RecordRow(
        dataset=dataset,
        record_id=record_id,
        record=str(hea.with_suffix("").resolve()),  # WFDB base record abs path
        hea_path=str(hea.resolve()),
        mat_path=str((hea.parent / mat_file).resolve()),
        n_leads=n_leads,
        fs=fs,
        n_samples=n_samples,
        age=age,
        sex=sex,
        labels=",".join(sorted(active)),
        y=y_to_string(y),
    )

def scan_dataset(name: str, root: Path, code2idx: Dict[str, int]) -> List[RecordRow]:
    rows: List[RecordRow] = []
    for hea in sorted(root.rglob("*.hea")):
        r = parse_hea(hea, name, code2idx)
        if r is not None:
            rows.append(r)
    return rows

def write_csv(rows: List[RecordRow], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rows[0]).keys()) if rows else [
        "dataset","record_id","record","hea_path","mat_path",
        "n_leads","fs","n_samples","age","sex","labels","y"
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))

def stratified_split(rows: List[RecordRow], train_ratio: float, seed: int):
    n = len(rows)
    if n == 0:
        return [], []

    Y = np.array([parse_y(r.y) for r in rows], dtype=int)
    idx = np.arange(n).reshape(-1, 1)

    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0,1).")
    test_size = 1.0 - float(train_ratio)

    idx_tr, _, idx_va, _ = iterative_train_test_split(idx, Y, test_size=test_size)

    train_idx = idx_tr.reshape(-1).astype(int).tolist()
    val_idx   = idx_va.reshape(-1).astype(int).tolist()

    train = [rows[i] for i in train_idx]
    val   = [rows[i] for i in val_idx]
    return train, val

def print_stats(rows: List[RecordRow], title: str):
    if not rows:
        print(f"[STATS] {title}: empty")
        return
    Y = np.array([parse_y(r.y) for r in rows], dtype=int)
    pos = Y.sum(axis=0).astype(int)
    missing = [SHARED_LABELS[i] for i, p in enumerate(pos) if p == 0]
    print(f"[STATS] {title}: n={len(rows)}, pos={pos.tolist()}, missing={missing}")

def debug_mapping_vs_hea(root: Path, code2idx: Dict[str, int], sample_n: int = 30):
    hea_files = sorted(root.rglob("*.hea"))[:200]
    codes = set()
    no_dx = 0
    for p in hea_files:
        txt = p.read_text(errors="ignore")
        c = extract_dx_codes_from_hea_text(txt)
        if not c:
            no_dx += 1
        codes.update(c)

    mapping_codes = set(code2idx.keys())
    inter = codes & mapping_codes

    print(f"[DEBUG] sampled hea files: {len(hea_files)}, no_dx_lines: {no_dx}")
    print(f"[DEBUG] unique Dx codes in sample: {len(codes)}")
    print(f"[DEBUG] shared mapping codes: {len(mapping_codes)}")
    print(f"[DEBUG] intersection codes: {len(inter)}")

    print("[DEBUG] sample Dx codes:", sorted(list(codes))[:sample_n])
    print("[DEBUG] sample mapping codes:", sorted(list(mapping_codes))[:sample_n])
    print("[DEBUG] sample intersection:", sorted(list(inter))[:sample_n])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, help="dx_mapping_scored.csv")
    ap.add_argument("--ptbxl", default="")
    ap.add_argument("--cpsc2018", default="")
    ap.add_argument("--georgia", default="")
    ap.add_argument("--csn", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    print("[INFO] Shared-6 order:", SHARED_LABELS)

    _, code2idx = load_shared_mapping_from_scored(Path(args.mapping).resolve())

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    datasets = {
        "PTB-XL": args.ptbxl,
        "CPSC2018": args.cpsc2018,
        "Georgia": args.georgia,
        "CSN": args.csn,
    }

    for name, p in datasets.items():
        if not p:
            continue
        root = Path(p).resolve()
        print(f"\n[INFO] Processing {name} from: {root}")

        if args.debug:
            debug_mapping_vs_hea(root, code2idx)

        rows = scan_dataset(name, root, code2idx)
        print(f"[INFO] Kept {len(rows)} records")

        write_csv(rows, out / name / "all.csv")

        if rows:
            tr, va = stratified_split(rows, args.train_ratio, args.seed)
            write_csv(tr, out / name / "train.csv")
            write_csv(va, out / name / "val.csv")
            print(f"[INFO] Wrote train={len(tr)} val={len(va)}")

            if args.stats:
                print_stats(tr, f"{name}/train")
                print_stats(va, f"{name}/val")
        else:
            write_csv([], out / name / "train.csv")
            write_csv([], out / name / "val.csv")
            print("[WARN] Empty rows; wrote empty CSVs with header only.")

    print("\n[DONE]")

if __name__ == "__main__":
    main()


# python /home/jiangwenhan/project/ECG-TTA-main/scripts/data_process/6_class.py \
#   --mapping /home/jiangwenhan/Dataset/ecg_raw/cinc2020/dx_mapping_scored.csv \
#   --ptbxl /home/jiangwenhan/Dataset/ecg_raw/cinc2020/training/ptb-xl \
#   --cpsc2018 /home/jiangwenhan/Dataset/ecg_raw/cinc2020/training/cpsc_2018 \
#   --georgia /home/jiangwenhan/Dataset/ecg_raw/cinc2020/training/georgia \
#   --out_dir /home/jiangwenhan/Dataset/project/ecgtta/ecg_processed/6_class \
#   --train_ratio 0.8 \
#   --stats \
#   --debug
