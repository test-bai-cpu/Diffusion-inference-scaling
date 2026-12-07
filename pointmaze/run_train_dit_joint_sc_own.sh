#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Ablation C: same as run_train_dit_joint_sc.sh (sc2, the draft run) except
# --sc_alt_frac 0, i.e. drafts only from the sample's own map. Per sample, the
# draft is: none (50%) or an estimate on the sample's own map (50%); no drafts
# from another map of the same task family, so the model never sees a draft
# that crosses the current map's walls. C vs sc2 isolates what those
# other-map (wrong) drafts add. Drafts are estimated at t + U{0..16}
# (--sc_max_lag), as in sc2. See MapConditionalGaussianDiffusion.set_self_cond
# and mapcond/dit_joint_models.py.
#
# Same data, shape and step budget as run_train_dit_joint_sc.sh, so
# state_<step>.pt compares directly with
# logs/mapcond-mazev1-seed2-dit-joint-sc-draft at the same step.
#
# usage: run_train_dit_joint_sc_own.sh

steps=1000000

python -m mapcond.train_multimap \
  --maps giant --variant_tasks 1 2 3 4 5 --variant_vars 0 1 2 3 4 5 6 7 8 9 10 11 \
  --backbone dit --dit_joint --self_cond --sc_alt_frac 0 --sc_max_lag 16 \
  --dit_hidden 256 --dit_heads 8 --dit_depth 4 \
  --dit_patch_size 4 --dit_mlp_ratio 4.0 \
  --pool_size 4 --cfg_dropout 0.1 \
  --n_train_steps "${steps}" \
  --savepath logs/mapcond-mazev1-seed2-dit-joint-sc-own/variants_train_giant \
  --device cuda \
  --variant_dir ../ogbench/data_gen_scripts/newdata_mazev1_seed2 \
  --variant_json_dir ../maze_update/maze_variants_seed2
