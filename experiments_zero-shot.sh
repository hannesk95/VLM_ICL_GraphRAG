#!/bin/bash
# Zero-shot and in-context learning (k examples PER CLASS: pc3/pc5/pc10 = 6/10/20 examples), multi-image, 5-fold CV.
# The pc conditions need the per_class option in icl.py / run.py and the pc conditions in build_registry().
set -e

# TASKS="breast head-neck liver kidney soft-tissue"
TASKS="breast head-neck liver kidney"
FOLDS="0 1 2 3 4"

#########################################
# Zero-shot experiments for various tasks
#########################################

# one-sequence datasets, 3 slices
for task in $TASKS; do
  for k in $FOLDS; do for split in val test; do
    python -m medvlm_bench.run run --root data/$task --out runs/zero-shot_$task --n-folds 5 --fold $k \
        --split $split --conditions zs_multiimage --n-images 3
  done; done
  python -m medvlm_bench.evaluate --out runs/zero-shot_$task --cv
done

# brain: T1c only, and all four sequences (3 slices each)
for k in $FOLDS; do for split in val test; do
  python -m medvlm_bench.run run --root data/brain --out runs/zero-shot_brain-T1c --n-folds 5 --fold $k \
      --split $split --conditions zs_multiimage --seqs T1c --n-images 3
#   python -m medvlm_bench.run run --root data/brain --out runs/zero-shot_brain-all --n-folds 5 --fold $k \
#       --split $split --conditions zs_multiimage --n-images 12
done; done
python -m medvlm_bench.evaluate --out runs/zero-shot_brain-T1c --cv
# python -m medvlm_bench.evaluate --out runs/zero-shot_brain-all --cv