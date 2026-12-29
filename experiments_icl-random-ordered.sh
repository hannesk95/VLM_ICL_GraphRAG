#!/bin/bash
# Zero-shot and in-context learning (k examples PER CLASS: pc3/pc5/pc10 = 6/10/20 examples), multi-image, 5-fold CV.
# The pc conditions need the per_class option in icl.py / run.py and the pc conditions in build_registry().
set -e

TASKS="breast head-neck liver kidney soft-tissue"
FOLDS="0 1 2 3 4"

#############################################################################
# In-context learning (random class-balanced sampling, ordered by similarity)
#############################################################################
RANDOM_CONDS="icl_balanced_pc3_multiimage_ordered icl_balanced_pc5_multiimage_ordered icl_balanced_pc10_multiimage_ordered"

for task in $TASKS; do
  for k in $FOLDS; do for split in val test; do
    python -m medvlm_bench.run run --root data/$task --out runs/icl_random-ordered_$task --n-folds 5 --fold $k \
        --split $split --n-images 3 --conditions $RANDOM_CONDS
  done; done
  python -m medvlm_bench.evaluate --out runs/icl_random-ordered_$task --cv
done

for k in $FOLDS; do for split in val test; do
  python -m medvlm_bench.run run --root data/brain --out runs/icl_random-ordered_brain-T1c --n-folds 5 --fold $k \
      --split $split --seqs T1c --n-images 3 --conditions $RANDOM_CONDS
done; done
python -m medvlm_bench.evaluate --out runs/icl_random-ordered_brain-T1c --cv
