import json
import numpy as np
from os.path import join
import os
from diffuser.guides.policies import Policy
import diffuser.datasets as datasets
import diffuser.utils as utils
from search.configs import Arguments
from search.base_policy import BasePolicy
from search.methods.base_guidance import BaseGuidance


        


class BasePipe:
    def __init__(self, args: Arguments, policy: BasePolicy, guidance: BaseGuidance=None, **kwargs):
        self.args = args
        self.policy = policy
        self.guidance = guidance
        self.setup(**kwargs)

    def setup(self, **kwargs):

        class Parser(utils.Parser):
            dataset: str = self.args.dataset
            config: str = 'config.pointmaze'
        
        #---------------------------------- setup ----------------------------------#

        args = Parser().parse_args('plan')
        args.diffusion_epoch = kwargs.get('diffusion_epoch', args.diffusion_epoch)

        # logger = utils.Logger(args)

        env = datasets.load_environment(args.dataset)

        #---------------------------------- loading ----------------------------------#

        model_dataset = getattr(self.args, 'model_dataset', '') or self.args.dataset
        diffusion_experiment = utils.load_diffusion(args.logbase, model_dataset, args.diffusion_loadpath, epoch=args.diffusion_epoch, device=self.args.device)

        diffusion = diffusion_experiment.ema
        diffusion.horizon = self.args.sampling_horizon   ## change the horizon at sampling time
        dataset = diffusion_experiment.dataset
        renderer = diffusion_experiment.renderer

        # ---- opt-in: swap in a MAP-CONDITIONAL generator (mapcond) ----
        # Default off => the block above is the unchanged repo path. When on, we
        # replace the map-blind diffusion with one trained on multiple maps and
        # its own shared normalizer; the env map is bound per task in experiment().
        self._mapcond_normalizer = None
        if getattr(self.args, 'use_map_cond', False):
            from mapcond.inference import load_mapcond_diffusion
            ckpt = self.args.map_cond_ckpt
            assert ckpt, "use_map_cond=True requires --map_cond_ckpt <state_*.pt>"
            mc_diffusion, mc_normalizer, mc_cfg = load_mapcond_diffusion(
                ckpt, device=self.args.device,
                use_ema=getattr(self.args, 'map_cond_use_ema', True),
                horizon=self.args.sampling_horizon,
                guidance_scale=getattr(self.args, 'map_cond_guidance', 0.0),
                sc_draft=getattr(self.args, 'map_cond_sc_draft', True),
            )
            diffusion = mc_diffusion
            self._mapcond_normalizer = mc_normalizer
            print(f"[mapcond] loaded map-conditional generator from {ckpt} "
                  f"(maps={mc_cfg['maps']}, canvas={mc_cfg['canvas_hw']}, "
                  f"guidance_scale={mc_diffusion.model.guidance_scale})")

        # use the map-conditional shared normalizer if we have one
        _normalizer = self._mapcond_normalizer or dataset.normalizer
        policy = Policy(diffusion, _normalizer)

        #----------------------------------- register attr -----------------------------#
        self.env = env
        self.env_policy = policy
        self.env_diffusion = diffusion
        self.env_args = args

        self.env_renderer = renderer
        self.env_diffusion_experiment = diffusion_experiment

        #---------------------------------- setup policy -------------------------------#
        self.policy.setup(policy, diffusion, **kwargs)
        if self.guidance is not None:
            self.guidance.update_env(self.env)

 

    def sample(self, **kwargs):
        env = self.env
        args = self.env_args
        renderer = self.env_renderer

        task_id = kwargs.get('task_id', self.args.task)
        savepath = kwargs.get('savepath', args.savepath)

        #---------------------------------- main loop ----------------------------------#

        observation, info = env.reset(options={"task_id": task_id})
        target = info["goal"]

        cond = {
            self.env_diffusion.horizon - 1: np.array([*target]),
            0: observation
        }

        total_reward = 0

        (action, samples), extras = self.policy(cond, guidance=self.guidance, **kwargs)

        sequence = samples.observations[0]  ## do not support parallel for now


        
        ## observations for rendering
        rollout = [observation.copy()]


        for t in range(env.max_episode_steps):
            next_waypoint = sequence[t+1] if t < len(sequence) - 1 else sequence[-1]
            action = (next_waypoint - observation) * 5.
            action = np.clip(action, -1, 1)
            next_observation, reward, terminal, truncated, _ = env.step(action)
            total_reward += reward
            # score = env.get_normalized_score(total_reward)
            # print(
            #     f't: {t} | r: {reward:.2f} | R: {total_reward:.2f} | {action}'
            # )

            if 'pointmaze' in args.dataset:
                xy = next_observation[:2]
                goal = env.cur_task_info['goal_xy']
                # print(
                #     f'maze | pos: {xy} | goal: {goal}'
                # )

            ## update rollout observations
            rollout.append(next_observation.copy())

            # logger.log(score=score, step=t)
            if t == 0: 
                fullpath = join(savepath, f'{t}.png')
                renderer.composite(fullpath, samples.observations, ncol=1)
                np.savez(join(savepath, 'plan.npz'), plan=samples.observations)

            # if t % args.vis_freq == 0 or terminal or truncated:
           
                # renderer.render_plan(join(args.savepath, f'{t}_plan.mp4'), samples.actions, samples.observations, state)

                ## save rollout thus far
                # renderer.composite(join(savepath, 'rollout.png'), np.array(rollout)[None], ncol=1)
                # np.savez(join(savepath,'rollout.npz'), rollout=np.array(rollout)[None])
                # input()
                # renderer.render_rollout(join(args.savepath, f'rollout.mp4'), rollout, fps=80)

                # logger.video(rollout=join(args.savepath, f'rollout.mp4'), plan=join(args.savepath, f'{t}_plan.mp4'), step=t)

            if terminal or truncated:
                break
                

            observation = next_observation
        
        ## to save computation, only save the last frame
        renderer.composite(join(savepath, 'rollout.png'), np.array(rollout)[None], ncol=1)
        np.savez(join(savepath,'rollout.npz'), rollout=np.array(rollout)[None])

        ## save result as a json file
        json_path = join(savepath, 'rollout.json')
        json_data = {'step': t, 'return': total_reward, 'term': terminal,
            'epoch_diffusion': self.env_diffusion_experiment.epoch, }
        json.dump(json_data, open(json_path, 'w'), indent=2, sort_keys=True)
        extras['total_reward'] = total_reward

        # Per-episode failure-mode attribution from the search method, if it
        # exposes one (adaptive_dfs does). Without this the mode counts are
        # computed and thrown away, and METRIC_COLS' collision_rate /
        # cornercut_rate / deadend_frac stay empty in results_detailed_*.csv.
        #
        # NOTE: eval() rescales any aggregated value <= 1 by 100, so a mode
        # count that averages below 1 per episode would be silently inflated.
        # Report FRACTIONS of rejections per mode (always in [0, 1]) and let
        # that rescaling turn them into honest percentages.
        summary_fn = getattr(self.guidance, 'summary', None)
        if callable(summary_fn):
            try:
                s = summary_fn() or {}
            except Exception:
                s = {}
            # Prefix-agnostic: adaptive_dfs emits adfs_*, staged_dfs emits
            # sdfs_*. Match on the suffix so a new method file does not have to
            # edit this block.
            def _mode_count(suffix):
                for k, v in s.items():
                    if k.endswith(suffix):
                        return float(v)
                return 0.0

            n_route = _mode_count('_n_route')
            n_local = _mode_count('_n_local')
            n_dead  = _mode_count('_n_dead_end')
            n_tot   = n_route + n_local + n_dead
            if n_tot > 0:
                extras['collision_rate'] = n_local / n_tot   # local-repair share
                extras['cornercut_rate'] = n_route / n_tot   # re-route share
                extras['deadend_frac']   = n_dead  / n_tot
            for k, v in s.items():
                if '_nfe_' in k:
                    extras[k] = float(v)
            # Budget pressure, per episode. Previously recoverable only by
            # parsing verbose log text, which is why the 6-cell adfs comparison
            # had to grep for it. Suffix-matched so a new method file inherits it.
            for suffix in ('_forced_best', '_budget_exhausted', '_rejections'):
                for k, v in s.items():
                    if k.endswith(suffix):
                        extras[k] = float(v)
                        break

        return extras


    def eval(self, num_samples, **kwargs):
        total_results = {}
        path = kwargs.pop('path', self.args.logging_dir)
        
        for i in range(num_samples):
            counter = len(os.listdir(path)) - 1
            savepath = join(path, f'{counter}')
            os.makedirs(savepath, exist_ok=True)
            kwargs['savepath'] = savepath
            results = self.sample(**kwargs)
            for key, value in results.items():
                if key not in total_results:
                    total_results[key] = 0
                total_results[key] += value
        
        for key in total_results:
            total_results[key] /= num_samples
            if total_results[key] <= 1: total_results[key] *= 100
        
        return total_results
        
    
    def _make_env(self, task_id=None):
        """Create env, loading OOD map from JSON when maze_json_dir is set."""
        env_kwargs = {}
        maze_json_dir = getattr(self.args, 'maze_json_dir', '')
        if maze_json_dir and task_id is not None:
            maze_type = self.env_args.dataset.split('-')[1]  # e.g. 'giant' from 'pointmaze-giant-...'
            json_file = os.path.join(maze_json_dir, f'{maze_type}_task{task_id}.json')
            env_kwargs['maze_json_file'] = json_file
            env_kwargs['maze_variant_idx'] = getattr(self.args, 'maze_variant_idx', 0)
        return datasets.load_environment(self.env_args.dataset, **env_kwargs)

    def experiment(self, **kwargs):
        exp_name = self.env_args.exp_name
        import time
        version = getattr(self.args, 'version', '')
        use_json = bool(getattr(self.args, 'maze_json_dir', ''))
        run_tag = version if version else time.strftime("%Y-%m-%d-%H:%M:%S", time.localtime())
        _dstag = f"_{self.args.run_tag}" if getattr(self.args, 'run_tag', '') else ''
        path = f"{self.args.logging_dir}/{self.args.dataset}{_dstag}/inference/{exp_name}/{run_tag}/"
        os.makedirs(path, exist_ok=True)
        with open(join(path, 'args.json'), 'w') as f:
            json.dump(vars(self.args), f, indent=2, sort_keys=True)
        super(utils.Parser, self.env_args).save(f"{path}/env_args.json",skip_unpicklable=True)

        returns = {}
        tasks = self.args.task
        for task_id in tasks:
            if use_json:
                self.env = self._make_env(task_id)
                self.env_renderer.env = self.env  # render background from OOD map
                if self.guidance is not None:
                    self.guidance.update_env(self.env)
            # ---- opt-in: bind THIS task's map onto the map-conditional unet ----
            # The map is constant across the episode, so binding once here lets
            # every unet(x, cond, t) call in guide_step see it -- no search edits.
            if getattr(self.args, 'use_map_cond', False):
                from mapcond.inference import bind_env_map
                self.env.reset(options={"task_id": task_id})
                grid = bind_env_map(self.env_diffusion.model, self.env)
                if grid is not None:
                    print(f"[mapcond] task {task_id}: bound env map grid {grid.shape}")
            total_results = self.eval(self.args.num_samples, path=path, task_id=task_id)
            returns[task_id] = total_results
            result_str = f"Task: {task_id} | Success Rate: {total_results['total_reward']:.2f}"
            with open(join(path, 'results.txt'), 'a') as f:
                f.write(result_str + '\n')
        returns['average'] = {}
        for key in total_results:
            returns['average'][key] = np.mean([returns[task][key] for task in tasks]).item()

        return returns

        


        


