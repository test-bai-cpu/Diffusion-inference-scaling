"""
Two non-diffusion baselines that answer the reviewer objection "if you
already have a BFS distance field to the goal, you already have the
solution":

  BFSGreedyPipe (--method bfs-greedy):  the literal version of that
      objection. Backtrack BFS parent pointers on the same 4-connected grid
      the main method's DistanceFieldVerifier uses, take the raw cell-center
      path, no shortcutting, no radius inflation.

  BFSCspacePipe (--method bfs-cspace):  the best-effort classical pipeline,
      to preempt "bfs-greedy is a strawman." Same BFS path, then
      string-pulled/shortcut using the agent's TRUE physical collision
      radius (read live from the env, not guessed) against both inflated
      wall boxes and the same diagonal corner-pinch geometry
      search/maze_verifier.py forbids during diffusion guidance.

Both subclass BasePipe and reuse setup()/eval()/experiment() UNCHANGED --
same env construction (including OOD maze_json_dir loading), same results
directory layout, same per-episode loop and averaging as the main method.
Only sample() is overridden, replacing "generate a plan with the diffusion
model" with "compute a BFS-derived reference path," while keeping the
downstream P-controller, env rollout, success check, and saved-file formats
byte-for-byte identical to search/base_pipeline.py:BasePipe.sample().

Nothing under search/methods/{dfs,bfs,tfg,
base_guidance}.py, search/base_pipeline.py, search/configs.py,
search/maze_verifier.py, search/distance_field*.py, run.py, or
search/script_utils.py is modified by this file.
"""
import json
import time
from os.path import join

import numpy as np

from search.base_pipeline import BasePipe
from search.bfs_planner import (
    get_agent_radius, bfs_backtrack_cells, forbidden_corner_points_np,
    shortcut_path, densify_path, path_length,
)


class _BFSBaselinePipe(BasePipe):
    """Shared real-env rollout for both BFS baselines. Reuses
    BasePipe.setup() unchanged, which also loads a diffusion checkpoint as
    a side effect -- that model is never called here; only the env,
    renderer, and args it sets up are used. This trades a harmless wasted
    model load for maximal setup-path fidelity with the main method.
    """

    METHOD_NAME = 'bfs-baseline'  # overridden by subclasses

    def setup(self, **kwargs):
        super().setup(**kwargs)
        # Per-episode extra metrics (wall-clock, path efficiency,
        # wall-hit fraction) accumulate here across every sample() call
        # made during eval()/experiment(), since those two methods are
        # inherited unchanged and give no other hook to collect them.
        # run_baselines.py reads this list after experiment() returns.
        self.extra_metrics_log = []

    def _build_waypoints(self, env, observation, target):
        """Return (waypoints, meta). waypoints: ordered list of (2,) float
        arrays, world xy, first == observation exactly, last == target
        exactly. meta: dict with at least 'optimal_length' (BFS shortest
        world-space path length, the fixed reference both baselines report
        path-efficiency against) and 'unreachable' (bool)."""
        raise NotImplementedError

    def sample(self, **kwargs):
        env = self.env
        args = self.env_args
        renderer = self.env_renderer

        task_id = kwargs.get('task_id', self.args.task)
        savepath = kwargs.get('savepath', args.savepath)

        observation, info = env.reset(options={"task_id": task_id})
        observation = np.asarray(observation, dtype=np.float64)
        target = np.asarray(info["goal"], dtype=np.float64)

        t0 = time.perf_counter()
        waypoints, meta = self._build_waypoints(env, observation, target)
        horizon = self.env_diffusion.horizon
        sequence = densify_path(waypoints, horizon)
        plan_time = time.perf_counter() - t0

        # ---- real-env rollout: byte-for-byte the same controller and loop
        # structure as search/base_pipeline.py:BasePipe.sample() ----
        total_reward = 0.0
        rollout = [observation.copy()]
        t = 0
        terminal = False
        t1 = time.perf_counter()
        for t in range(env.max_episode_steps):
            next_waypoint = sequence[t + 1] if t < len(sequence) - 1 else sequence[-1]
            action = (next_waypoint - observation) * 5.
            action = np.clip(action, -1, 1)
            next_observation, reward, terminal, truncated, _ = env.step(action)
            total_reward += reward
            rollout.append(next_observation.copy())
            if terminal or truncated:
                break
            observation = next_observation
        rollout_time = time.perf_counter() - t1
        rollout_arr = np.array(rollout)

        # ---- save outputs in the same format/keys as the main method ----
        plan_for_save = sequence[None]
        renderer.composite(join(savepath, '0.png'), plan_for_save, ncol=1)
        np.savez(join(savepath, 'plan.npz'), plan=plan_for_save)
        renderer.composite(join(savepath, 'rollout.png'), rollout_arr[None], ncol=1)
        np.savez(join(savepath, 'rollout.npz'), rollout=rollout_arr[None])

        json_path = join(savepath, 'rollout.json')
        json.dump(
            {'step': int(t), 'return': float(total_reward), 'term': bool(terminal),
             'epoch_diffusion': 'unused (bfs-baseline: setup() loads a checkpoint '
                                 'for env/renderer fidelity, but no diffusion call '
                                 'is ever made)'},
            open(json_path, 'w'), indent=2, sort_keys=True,
        )

        # ---- extra metrics, kept OUT of the returned dict ----
        # BasePipe.eval() rescales any *averaged* value <= 1 by x100 (see
        # its own comment in base_pipeline.py) so that failure-mode
        # fractions read as honest percentages. That rescale would silently
        # corrupt sub-second wall-clock numbers if they lived in this dict,
        # so timing/path/collision metrics are stashed on self and written
        # to their own CSV by run_baselines.py instead.
        wall_hit_frac = self._rollout_wall_hit_frac(env, rollout_arr)
        opt_len = meta.get('optimal_length', float('nan'))
        act_len = path_length(rollout_arr)
        self.extra_metrics_log.append({
            'task_id': task_id,
            'maze_variant_idx': getattr(self.args, 'maze_variant_idx', 0),
            'success': float(total_reward),
            'plan_time_sec': plan_time,
            'rollout_time_sec': rollout_time,
            'wall_clock_sec': plan_time + rollout_time,
            'path_len_actual': act_len,
            'path_len_optimal': opt_len,
            'path_efficiency': (opt_len / act_len) if act_len > 1e-9 else 0.0,
            'wall_hit_frac': wall_hit_frac,
            'unreachable': float(meta.get('unreachable', False)),
        })

        return {
            'total_reward': float(total_reward),
            'compute': 0.0,   # zero diffusion NFEs: no denoising network calls at all
            'steps': float(t + 1),
        }

    @staticmethod
    def _rollout_wall_hit_frac(env, rollout_xy: np.ndarray) -> float:
        """Fraction of ACTUAL rollout positions whose grid cell is a wall in
        env.maze_map -- the visited-cell-vs-wall check used on saved
        diffusion plans in the (archived) door-bias analysis, applied here
        to the real physical trajectory instead. Expected to
        be ~0 for these baselines (the reference path never targets a wall
        cell by construction, and MuJoCo's contact solver blocks true
        interpenetration even under the P-controller's imperfect tracking)
        -- reported explicitly rather than assumed, and directly comparable
        to the wall-tunnelling rates of diffusion plans.
        """
        H, W = env.maze_map.shape
        hits = 0
        for xy in rollout_xy:
            i, j = env.xy_to_ij(xy)
            if 0 <= i < H and 0 <= j < W and env.maze_map[i, j] == 1:
                hits += 1
        return hits / max(1, len(rollout_xy))


class BFSGreedyPipe(_BFSBaselinePipe):
    """Baseline 1 (--method bfs-greedy): the literal 'you already have the
    solution' baseline. No shortcutting, no radius inflation -- exactly
    what 'just use the distance field' gets you.
    """
    METHOD_NAME = 'bfs-greedy'

    def _build_waypoints(self, env, observation, target):
        start_ij = env.xy_to_ij(observation)
        goal_ij = env.xy_to_ij(target)
        cells = bfs_backtrack_cells(env.maze_map, start_ij, goal_ij, connectivity=4)

        if cells is None:
            # Unreachable at grid resolution -- shouldn't happen on a valid
            # maze/task pairing, but fail soft (a losing episode) rather
            # than crashing a 1200-episode sweep, and flag it explicitly.
            waypoints = [observation, target]
            return waypoints, {
                'optimal_length': float(np.linalg.norm(target - observation)),
                'unreachable': True,
            }

        cell_centers = [np.asarray(env.ij_to_xy(c), dtype=np.float64) for c in cells]
        waypoints = [observation] + cell_centers + [target]
        optimal_length = path_length(np.asarray(waypoints))
        return waypoints, {'optimal_length': optimal_length, 'unreachable': False}


class BFSCspacePipe(_BFSBaselinePipe):
    """Baseline 2 (--method bfs-cspace): the best-effort classical pipeline.
    Same BFS cell path as bfs-greedy, then string-pulled using the agent's
    true physical collision radius (search.bfs_planner.get_agent_radius,
    read live from the env's MuJoCo model) to validate every candidate
    straight-line shortcut against (a) wall cells inflated by that radius
    and (b) the same diagonal zero-width corner-pinch points
    search/maze_verifier.py's MazeVerifier forbids during diffusion
    guidance -- re-derived in pure numpy (bfs_planner.forbidden_corner_points_np)
    since that module's version is torch/env-coupled for gradient guidance,
    not a hard collision test.
    """
    METHOD_NAME = 'bfs-cspace'

    def _build_waypoints(self, env, observation, target):
        start_ij = env.xy_to_ij(observation)
        goal_ij = env.xy_to_ij(target)
        cells = bfs_backtrack_cells(env.maze_map, start_ij, goal_ij, connectivity=4)

        if cells is None:
            waypoints = [observation, target]
            return waypoints, {
                'optimal_length': float(np.linalg.norm(target - observation)),
                'unreachable': True,
            }

        cell_centers = [np.asarray(env.ij_to_xy(c), dtype=np.float64) for c in cells]
        raw_waypoints = [observation] + cell_centers + [target]
        optimal_length = path_length(np.asarray(raw_waypoints))

        agent_radius = get_agent_radius(env)
        maze_unit = float(env._maze_unit)
        wall_half_extent = maze_unit / 2.0 + agent_radius
        wall_centers = [
            np.asarray(env.ij_to_xy((i, j)), dtype=np.float64)
            for i in range(env.maze_map.shape[0])
            for j in range(env.maze_map.shape[1])
            if env.maze_map[i, j] == 1
        ]
        corner_points = forbidden_corner_points_np(
            env.maze_map, maze_unit, float(env._offset_x), float(env._offset_y)
        )

        shortcut = shortcut_path(
            raw_waypoints, wall_centers, wall_half_extent, corner_points,
            corner_radius=agent_radius,
        )
        return shortcut, {
            'optimal_length': optimal_length,
            'unreachable': False,
            'agent_radius': agent_radius,
        }
