#!/usr/bin/env bash
set -euo pipefail

GPU=${GPU:-5}
TASK=${TASK:-cls_6class}
METHOD=${METHOD:-beatrhythmtta}

SRC=${SRC:-ptbxl}

# online settings
ONLINE_K=${ONLINE_K:-5}              # each sample update k times
EPISODIC=${EPISODIC:-false}           # true=reset per sample, false=cumulative
RESET_SCOPE=${RESET_SCOPE:-sample}   # keep semantic clear

# IMPORTANT: online per-sample => batch_size=1 strongly recommended
BS=${BS:-1}

# domains
DOMAINS=(ptbxl georgia cpsc)
TARGETS=()   # empty => run all targets != SRC

TS="$(date +%Y%m%d_%H%M%S)"
OUT_ROOT=${OUT_ROOT:-${ECGTTA_OUTPUT_DIR:-outputs/ecgtta_outputs}/test/${TASK}/online}
RUN_TAG="method-${METHOD}__k-${ONLINE_K}__epi-${EPISODIC}__bs-${BS}"
# build targets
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
  echo "Running ONLINE-TTA ${SRC} -> ${TGT} | GPU=${GPU} | k=${ONLINE_K} | episodic=${EPISODIC} | bs=${BS}"
  RUN_DIR="${OUT_ROOT}/${RUN_TAG}/${SRC}_to_${TGT}/${TS}"
  CUDA_VISIBLE_DEVICES=${GPU} python main.py \
    task.mode=test \
    task=${TASK} \
    dataset=${TGT} \
    test=${SRC} \
    name_source=${SRC} \
    method=${METHOD} \
    method.update_unit=sample \
    method.online_k=${ONLINE_K} \
    method.episodic=${EPISODIC} \
    method.reset_scope=${RESET_SCOPE} \
    evaluation.batch_size=${BS} \
    hydra.run.dir="${RUN_DIR}" 
done

echo "DONE."
