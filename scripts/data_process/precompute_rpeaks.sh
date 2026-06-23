#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}
SCRIPT="scripts/data_process/precompute_rpeaks.py"

BASE_IN=${BASE_IN:-${ECGTTA_PROCESSED_DIR:-/path/to/ecg_processed}}

WORKERS=${WORKERS:-8}
CHUNKSIZE=${CHUNKSIZE:-16}
FS_OVERRIDE=${FS_OVERRIDE:-0}

# ---- 6-class datasets ----
declare -a CSV_6CLASS=(
  "$BASE_IN/6_class/CPSC2018/all.csv"
  "$BASE_IN/6_class/Georgia/all.csv"
  "$BASE_IN/6_class/PTB-XL/all.csv"
)

run_one () {
  local csv_path="$1"
  local task="$2"

  if [[ ! -f "$csv_path" ]]; then
    echo "[WARN] missing: $csv_path"
    return 0
  fi

  # dataset name = parent folder of all.csv
  local ds
  ds="$(basename "$(dirname "$csv_path")")"

  # output directly into the dataset folder (same folder as all.csv)
  local out_dir
  out_dir="$(dirname "$csv_path")"
  mkdir -p "$out_dir"

  local out_npz="$out_dir/rpeaks_${ds}.npz"

  echo "============================================================"
  echo "[RUN] task=$task dataset=$ds"
  echo "  csv: $csv_path"
  echo "  out: $out_npz"
  echo "  workers: $WORKERS  chunksize: $CHUNKSIZE  fs_override: $FS_OVERRIDE"
  echo "============================================================"

  "$PYTHON" "$SCRIPT" \
    --csv "$csv_path" \
    --out "$out_npz" \
    --workers "$WORKERS" \
    --chunksize "$CHUNKSIZE" \
    --fs "$FS_OVERRIDE" \
    --lead 1

  echo "[OK] saved: $out_npz"
}

echo "[INFO] Precompute r-peaks for all datasets"
echo

for csv in "${CSV_6CLASS[@]}"; do
  run_one "$csv" "6_class"
done

echo
echo "[DONE] All finished."
