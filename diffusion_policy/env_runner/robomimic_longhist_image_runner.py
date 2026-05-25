import os
import wandb
import numpy as np
import torch
import collections
import pathlib
import tqdm
import h5py
import math
import dill
import wandb.sdk.data_types.video as wv
from diffusion_policy.gym_util.async_vector_env import AsyncVectorEnv
from diffusion_policy.gym_util.sync_vector_env import SyncVectorEnv
from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper
from diffusion_policy.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from diffusion_policy.model.common.rotation_transformer import RotationTransformer

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from diffusion_policy.env.robomimic.multimodal_square_wrapper import MultimodalSquareWrapper
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils


def create_env(env_meta, shape_meta, enable_render=True):
    modality_mapping = collections.defaultdict(list)
    for key, attr in shape_meta['obs'].items():
        modality_mapping[attr.get('type', 'low_dim')].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False, 
        render_offscreen=enable_render,
        use_image_obs=enable_render, 
    )
    return env


class RobomimicImageRunner(BaseImageRunner):
    """
    Robomimic envs already enforces number of steps.
    """

    def __init__(self, 
            output_dir,
            dataset_path,
            shape_meta:dict,
            n_train=10,
            n_train_vis=3,
            train_start_idx=0,
            n_test=22,
            n_test_vis=6,
            test_start_seed=10000,
            max_steps=400,
            n_obs_steps=2,
            n_action_steps=8,
            render_obs_key='agentview_image',
            fps=10,
            crf=22,
            past_action=False,
            abs_action=False,
            tqdm_interval_sec=5.0,
            n_envs=None,
            ptp_n_samples=1,
            subsample_frames=1,
        ):
        super().__init__(output_dir)
        # PTP (Past-Token Prediction) test-time selection: when > 1, sample
        # `ptp_n_samples` action trajectories per step once enough history is
        # accumulated, then pick the one whose predicted past actions best
        # match the actually-executed past actions (lowest MSE in normalized
        # action space). Default 1 = disabled, original behavior. Requires a
        # full-past policy (n_past_action_steps=None); asserted in run().
        self.ptp_n_samples = int(ptp_n_samples)
        # Subsample-frames test-time conditioning: the env wrapper accumulates
        # `n_obs_steps * subsample_frames` raw frames, and at each policy step
        # we keep every K-th to recover `n_obs_steps` tokens spanning K frames
        # apart. Default 1 = no subsampling, bit-identical to the original.
        self.subsample_frames = int(subsample_frames)

        if n_envs is None:
            n_envs = n_train + n_test

        # assert n_obs_steps <= n_action_steps
        dataset_path = os.path.expanduser(dataset_path)
        robosuite_fps = 20
        steps_per_render = max(robosuite_fps // fps, 1)

        # read from dataset
        env_meta = FileUtils.get_env_metadata_from_dataset(
            dataset_path)
        # disable object state observation
        env_meta['env_kwargs']['use_object_obs'] = False

        rotation_transformer = None
        if abs_action:
            env_meta['env_kwargs']['controller_configs']['control_delta'] = False
            rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

        def env_fn():
            robomimic_env = create_env(
                env_meta=env_meta, 
                shape_meta=shape_meta
            )
            # Robosuite's hard reset causes excessive memory consumption.
            # Disabled to run more envs.
            # https://github.com/ARISE-Initiative/robosuite/blob/92abf5595eddb3a845cd1093703e5a3ccd01e77e/robosuite/environments/base.py#L247-L248
            robomimic_env.env.hard_reset = False
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    MultimodalSquareWrapper(
                        RobomimicImageWrapper(
                            env=robomimic_env,
                            shape_meta=shape_meta,
                            init_state=None,
                            render_obs_key=render_obs_key
                        )
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render
                ),
                n_obs_steps=n_obs_steps * subsample_frames,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        # For each process the OpenGL context can only be initialized once
        # Since AsyncVectorEnv uses fork to create worker process,
        # a separate env_fn that does not create OpenGL context (enable_render=False)
        # is needed to initialize spaces.
        def dummy_env_fn():
            robomimic_env = create_env(
                    env_meta=env_meta,
                    shape_meta=shape_meta,
                    enable_render=False
                )
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    MultimodalSquareWrapper(
                        RobomimicImageWrapper(
                            env=robomimic_env,
                            shape_meta=shape_meta,
                            init_state=None,
                            render_obs_key=render_obs_key
                        )
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render
                ),
                n_obs_steps=n_obs_steps * subsample_frames,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()
        env_init_fn_dills = list()

        # train
        # Note: long-square's demos.hdf5 does not contain `data/demo_N/states`
        # arrays (only obs, actions, rewards, dones). Since the
        # MultimodalSquareWrapper.reset() overrides init_state with its own
        # hardcoded reset_state anyway, we set init_state=None for all train
        # rollouts (matches LDP's longhist runner).
        with h5py.File(dataset_path, 'r') as f:
            for i in range(n_train):
                train_idx = train_start_idx + i
                enable_render = i < n_train_vis
                init_state = None

                def init_fn(env, init_state=init_state, 
                    enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath(
                            'media', wv.util.generate_id() + ".mp4")
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to init_state reset (extra .env hop for the MultimodalSquareWrapper layer)
                    assert isinstance(env.env.env, MultimodalSquareWrapper)
                    assert isinstance(env.env.env.env, RobomimicImageWrapper)
                    env.env.env.env.init_state = init_state

                env_seeds.append(train_idx)
                env_prefixs.append('train/')
                env_init_fn_dills.append(dill.dumps(init_fn))
        
        # test
        for i in range(n_test):
            seed = test_start_seed + i
            enable_render = i < n_test_vis

            def init_fn(env, seed=seed, 
                enable_render=enable_render):
                # setup rendering
                # video_wrapper
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath(
                        'media', wv.util.generate_id() + ".mp4")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename

                # switch to seed reset (extra .env hop for the MultimodalSquareWrapper layer)
                assert isinstance(env.env.env, MultimodalSquareWrapper)
                assert isinstance(env.env.env.env, RobomimicImageWrapper)
                env.env.env.env.init_state = None
                env.seed(seed)

            env_seeds.append(seed)
            env_prefixs.append('test/')
            env_init_fn_dills.append(dill.dumps(init_fn))

        env = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn)
        # env = SyncVectorEnv(env_fns)


        self.env_meta = env_meta
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.past_action = past_action
        self.max_steps = max_steps
        self.rotation_transformer = rotation_transformer
        self.abs_action = abs_action
        self.tqdm_interval_sec = tqdm_interval_sec

    def run(self, policy: BaseImagePolicy):
        device = policy.device
        dtype = policy.dtype
        env = self.env

        use_ptp_selection = self.ptp_n_samples > 1
        if use_ptp_selection:
            n_past = getattr(policy, 'n_past_action_steps', None)
            assert n_past is None, (
                f"PTP test-time selection (ptp_n_samples={self.ptp_n_samples}) "
                f"requires a full-past policy (n_past_action_steps=None), got "
                f"n_past_action_steps={n_past}"
            )

        # plan for rollout
        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        # allocate data
        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0,this_n_active_envs)
            
            this_init_fns = self.env_init_fn_dills[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                this_init_fns.extend([self.env_init_fn_dills[0]]*n_diff)
            assert len(this_init_fns) == n_envs

            # init envs
            env.call_each('run_dill_function', 
                args_list=[(x,) for x in this_init_fns])

            # start rollout
            obs = env.reset()
            past_action = None
            policy.reset()

            env_name = self.env_meta['env_name']
            pbar = tqdm.tqdm(total=self.max_steps, desc=f"Eval {env_name}Image {chunk_idx+1}/{n_chunks}",
                leave=False, mininterval=self.tqdm_interval_sec)

            # PTP test-time selection state (only used when ptp_n_samples > 1).
            act_hist = collections.deque(maxlen=self.n_obs_steps - 1)
            ptp_past_len = self.n_obs_steps - 1
            ptp_argmin_counts = np.zeros(self.ptp_n_samples, dtype=np.int64)

            done = False
            while not done:
                # create obs dict
                np_obs_dict = dict(obs)
                # Subsample raw obs frames before policy call: env wrapper
                # accumulates n_obs_steps*subsample_frames raw frames; we
                # keep every K-th to recover n_obs_steps tokens. No-op when
                # subsample_frames=1 (slice [0::1] = full sequence).
                if self.subsample_frames > 1:
                    np_obs_dict = {
                        k: v[:, self.subsample_frames - 1::self.subsample_frames]
                        for k, v in np_obs_dict.items()
                    }
                if self.past_action and (past_action is not None):
                    # TODO: not tested
                    np_obs_dict['past_action'] = past_action[
                        :,-(self.n_obs_steps-1):].astype(np.float32)

                # device transfer
                obs_dict = dict_apply(np_obs_dict,
                    lambda x: torch.from_numpy(x).to(
                        device=device))

                ptp_active = use_ptp_selection and len(act_hist) >= ptp_past_len
                if ptp_active:
                    sample_eff = self.ptp_n_samples
                    obs_dict = dict_apply(
                        obs_dict,
                        lambda x: x.repeat((sample_eff,) + (1,) * (x.ndim - 1)),
                    )
                else:
                    sample_eff = 1

                # run policy
                with torch.no_grad():
                    action_dict = policy.predict_action({'obs': obs_dict})

                if ptp_active:
                    def _split(x):
                        return x.view((sample_eff, x.shape[0] // sample_eff) + x.shape[1:])
                    sampled_action_pred = _split(action_dict['action_pred'])
                    sampled_action      = _split(action_dict['action'])

                    past_np = np.concatenate(list(act_hist), axis=1)
                    past_t = torch.as_tensor(past_np, device=device, dtype=sampled_action_pred.dtype)
                    past_norm = policy.normalizer['action'].normalize(past_t)
                    pred_past = sampled_action_pred[:, :, :ptp_past_len]
                    pred_past_norm = policy.normalizer['action'].normalize(pred_past)
                    mses = torch.nn.functional.mse_loss(
                        pred_past_norm,
                        past_norm.unsqueeze(0).expand(pred_past_norm.shape),
                        reduction='none',
                    ).mean(dim=list(range(2, pred_past_norm.ndim)))
                    _, best_idx = torch.min(mses, dim=0)
                    action = sampled_action[
                        best_idx, torch.arange(sampled_action.shape[1])
                    ].detach().cpu().numpy()
                    ptp_argmin_counts += np.bincount(
                        best_idx.cpu().numpy(), minlength=self.ptp_n_samples
                    )
                else:
                    np_action_dict = dict_apply(action_dict,
                        lambda x: x.detach().to('cpu').numpy() if isinstance(x, torch.Tensor) else x)
                    action = np_action_dict['action']

                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")

                if use_ptp_selection:
                    for i in range(action.shape[1]):
                        act_hist.append(action[:, i:i+1])

                # step env
                env_action = action
                if self.abs_action:
                    env_action = self.undo_transform_action(action)

                obs, reward, done, info = env.step(env_action)
                done = np.all(done)
                past_action = action

                # update pbar
                pbar.update(action.shape[1])
            pbar.close()

            if use_ptp_selection:
                total = int(ptp_argmin_counts.sum())
                print(f"[PTP] chunk {chunk_idx+1}/{n_chunks} argmin distribution "
                      f"(N={self.ptp_n_samples}, scored_steps={total}): "
                      f"{ptp_argmin_counts.tolist()}")

            # collect data for this round
            all_video_paths[this_global_slice] = env.render()[this_local_slice]
            all_rewards[this_global_slice] = env.call('get_attr', 'reward')[this_local_slice]
        # clear out video buffer
        _ = env.reset()
        
        # log
        max_rewards = collections.defaultdict(list)
        log_data = dict()
        # results reported in the paper are generated using the commented out line below
        # which will only report and average metrics from first n_envs initial condition and seeds
        # fortunately this won't invalidate our conclusion since
        # 1. This bug only affects the variance of metrics, not their mean
        # 2. All baseline methods are evaluated using the same code
        # to completely reproduce reported numbers, uncomment this line:
        # for i in range(len(self.env_fns)):
        # and comment out this line
        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            max_reward = np.max(all_rewards[i])
            max_rewards[prefix].append(max_reward)
            log_data[prefix+f'sim_max_reward_{seed}'] = max_reward

            # visualize sim
            video_path = all_video_paths[i]
            if video_path is not None:
                sim_video = wandb.Video(video_path)
                log_data[prefix+f'sim_video_{seed}'] = sim_video
        
        # log aggregate metrics
        for prefix, value in max_rewards.items():
            name = prefix+'mean_score'
            value = np.mean(value)
            log_data[name] = value

        return log_data

    def undo_transform_action(self, action):
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm
            action = action.reshape(-1,2,10)

        d_rot = action.shape[-1] - 4
        pos = action[...,:3]
        rot = action[...,3:3+d_rot]
        gripper = action[...,[-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([
            pos, rot, gripper
        ], axis=-1)

        if raw_shape[-1] == 20:
            # dual arm
            uaction = uaction.reshape(*raw_shape[:-1], 14)

        return uaction
