#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Full 60-maze rollout evaluation of the joint-attention DiT with
# self-conditioning (sc2, trained by run_train_dit_joint_sc.sh with the fixed
# fresh-noise draft recipe; local copy in logs/mapcond-mazev1-seed2-dit-joint-sc-draft).
# 5 tasks x 4 difficulty levels x 3 variants of maze_update/maze_variants,
# 40 DFS samples each.
#
# Reproduces the reference runs (args.json of both checked against this script):
#   draft=true  -> logs/pointmaze-giant-newvar-navigate-v0_dit-joint-sc-draft-s1000000-w2
#   draft=false -> logs/pointmaze-giant-newvar-navigate-v0_dit-joint-sc-nodraft-s1000000-w2
# Search settings are shared with the GF / DiT 60-maze runs: corner + distance
# field, dfs_threshold_base 3 noise_scaled, trans threshold 40.
#
# Compare arms at matched steps rather than at "best" -- picking a checkpoint by
# its score on these same 60 mazes and then reporting on them would be selecting
# on the test set.
#
# usage: run_dit_eval.sh [step] [guidance] [draft] [model]
#   step      checkpoint step, default 1000000
#   guidance  CFG scale (--map_cond_guidance), default 2
#   draft     true|false: feed the model its own previous x0 estimate as the
#             self-conditioning draft at inference (--map_cond_sc_draft), default true
#   model     which joint-DiT run: logs/mapcond-mazev1-seed2-dit-joint-<model>.
#             sc-draft (default) = sc2, run tag dit-joint-sc-{draft,nodraft}-...
#             sc-own = ablation C (run_train_dit_joint_sc_own.sh),
#                      run tag dit-joint-sc-own-{draft,nodraft}-...
#
# Output: results_dfs_pointmaze-giant-newvar-navigate-v0_<run_tag>.txt, one line
# per maze, APPENDED -- rename or delete it before re-running the same tag, or
# the two runs end up interleaved in one file. The per-maze dirs under
# logs/pointmaze-giant-newvar-navigate-v0_<run_tag>/ are overwritten.

step="${1:-1000000}"
guidance="${2:-2}"
draft="${3:-true}"
model="${4:-sc-draft}"
ckpt="logs/mapcond-mazev1-seed2-dit-joint-${model}/variants_train_giant/state_${step}.pt"

if [ ! -f "${ckpt}" ]; then
  echo "checkpoint not found: ${ckpt}" >&2
  exit 1
fi

case "${draft}" in
  true)  draft_tag="draft" ;;
  false) draft_tag="nodraft" ;;
  *) echo "draft must be true or false, got: ${draft}" >&2; exit 1 ;;
esac

method="dfs"
if [ "${model}" = "sc-draft" ]; then
  run_tag="dit-joint-sc-${draft_tag}-s${step}-w${guidance}"   # sc2: historical tags
else
  run_tag="dit-joint-${model}-${draft_tag}-s${step}-w${guidance}"
fi
log_dir="logs/run_outputs"
mkdir -p "${log_dir}"

echo "[eval] ckpt=${ckpt} guidance=${guidance} draft=${draft} run_tag=${run_tag}"

for task in 1 2 3 4 5; do
  for level_idx in 0 1 2 3; do
    level=$((level_idx + 1))

    for v in 0 1 2; do
      maze_variant_idx=$((level_idx * 3 + v))
      variant=$((v + 1))
      version="${method}-task${task}-level${level}-variant${variant}"
      timestamp="$(date +%Y%m%d-%H%M%S)"
      terminal_log="${log_dir}/${run_tag}_task${task}_level${level}_variant${variant}_${method}_${timestamp}.log"

      echo "Running task ${task}, level ${level}, maze_variant_idx ${maze_variant_idx} with method ${method}"
      echo "Saving terminal output to ${terminal_log}"

      MUJOCO_GL=egl python run.py \
        --dataset pointmaze-giant-newvar-navigate-v0 \
        --method "${method}" \
        --maze_json_dir ../maze_update/maze_variants \
        --maze_variant_idx "${maze_variant_idx}" \
        --version "${version}" \
        --task "${task}" \
        --num_samples 40 \
        --use_map_cond \
        --map_cond_ckpt "${ckpt}" \
        --map_cond_guidance "${guidance}" \
        --device cuda \
        --corner_radius_frac 0.25 --corner_transition_weight 10.0 \
        --use_distance_field --dist_mode sum --dist_omega 0.5 \
        --dfs_threshold_base 3 --dfs_threshold_shape noise_scaled --dfs_trans_threshold 40 \
        --verifier_monitor --verifier_monitor_freq 10 \
        --map_cond_sc_draft "${draft}" \
        --run_tag "${run_tag}" \
        2>&1 | tee "${terminal_log}"
    done
  done
done
