#!/usr/bin/env bash
set -e

GPU=${GPU:-0}
TASK=cls_6class
METHOD=beatrhythmtta
SRC=ptbxl

DOMAINS=(ptbxl georgia cpsc)
TARGETS=()   

if [ ${#TARGETS[@]} -eq 0 ]; then
  TGTS=()
  for d in "${DOMAINS[@]}"; do
    [ "$d" = "$SRC" ] && continue
    TGTS+=("$d")
  done
else
  TGTS=("${TARGETS[@]}")
fi

for TGT in "${TGTS[@]}"; do
  [ "$TGT" = "$SRC" ] && continue
  echo "Running ${SRC} -> ${TGT} on GPU ${GPU}"
  CUDA_VISIBLE_DEVICES=${GPU} python main.py \
    task.mode=test \
    task=${TASK} \
    dataset=${TGT} \
    test=${SRC} \
    name_source=${SRC} \
    method=${METHOD}
done


echo "DONE."
