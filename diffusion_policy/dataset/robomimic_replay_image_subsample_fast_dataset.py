from typing import Dict, List
import torch
import numpy as np
import h5py
from tqdm import tqdm
import zarr
import os
import shutil
import copy
import json
import hashlib
from filelock import FileLock
from threadpoolctl import threadpool_limits
import concurrent.futures
import multiprocessing
from omegaconf import OmegaConf
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.dataset.base_dataset import BaseImageDataset, LinearNormalizer
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, Jpeg2k
from diffusion_policy.common.replay_buffer import ReplayBuffer
# NOTE: long_square fast-subsample fork — imports the copied sampler module so the
# strided-read optimization is fully isolated from the production pipeline.
from diffusion_policy.common.sampler_subsample_fast import SequenceSampler, get_val_mask, ImprovedDatasetSampler, downsample_mask
from diffusion_policy.common.normalize_util import (
    robomimic_abs_action_only_normalizer_from_stat,
    robomimic_abs_action_only_dual_arm_normalizer_from_stat,
    get_range_normalizer_from_stat,
    get_image_range_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats
)
register_codecs()

class RobomimicReplayImageDataset(BaseImageDataset):
    def __init__(self,
            shape_meta: dict,
            dataset_path: str,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            abs_action=False,
            rotation_rep='rotation_6d', # ignored when abs_action=False
            use_legacy_normalizer=False,
            use_cache=False,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            subsample_frames=1,
            subsampling_method='uniform',
        ):
        # subsample_frames: spacing between obs tokens in raw demo frames.
        # = 1 keeps every frame (original behavior). With subsample_frames=K,
        # the sampler grabs n_obs_steps*K raw frames for the obs window and
        # __getitem__ keeps every K-th, so n_obs_steps tokens span K*n_obs_steps
        # actual frames of demo. Future actions are always taken from the most
        # recent (horizon - n_obs_steps) raw frames; past actions are
        # subsampled to align with past obs.
        assert subsample_frames >= 1, "subsample_frames must be >= 1"
        assert subsampling_method == 'uniform', \
            f"only 'uniform' is supported here, got {subsampling_method!r}"
        self.subsample_frames = int(subsample_frames)
        self.subsampling_method = subsampling_method
        rotation_transformer = RotationTransformer(
            from_rep='axis_angle', to_rep=rotation_rep)

        replay_buffer = None
        self.dataset_path = dataset_path
        if use_cache:
            cache_zarr_path = dataset_path + '.zarr.zip'
            cache_lock_path = cache_zarr_path + '.lock'
            print('Acquiring lock on cache.')
            with FileLock(cache_lock_path):
                if not os.path.exists(cache_zarr_path):
                    # cache does not exists
                    try:
                        print('Cache does not exist. Creating!')
                        # store = zarr.DirectoryStore(cache_zarr_path)
                        replay_buffer = _convert_robomimic_to_replay(
                            store=zarr.MemoryStore(), 
                            shape_meta=shape_meta, 
                            dataset_path=dataset_path, 
                            abs_action=abs_action, 
                            rotation_transformer=rotation_transformer)
                        print('Saving cache to disk.')
                        with zarr.ZipStore(cache_zarr_path) as zip_store:
                            replay_buffer.save_to_store(
                                store=zip_store
                            )
                    except Exception as e:
                        shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print('Loading cached ReplayBuffer from Disk.')
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
                    print('Loaded!')
        else:
            replay_buffer = _convert_robomimic_to_replay(
                store=zarr.MemoryStore(), 
                shape_meta=shape_meta, 
                dataset_path=dataset_path, 
                abs_action=abs_action, 
                rotation_transformer=rotation_transformer)

        rgb_keys = list()
        lowdim_keys = list()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)
        
        # for key in rgb_keys:
        #     replay_buffer[key].compressor.numthreads=1

        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k raw obs frames (k = n_obs_steps * subsample_frames)
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps * self.subsample_frames

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)
        # Sampler returns (horizon - n_obs_steps) future frames plus
        # n_obs_steps * subsample_frames raw frames for the obs window.
        # When subsample_frames=1 this reduces to the original `horizon`.
        sampler_sequence_length = (
            (horizon - n_obs_steps) + n_obs_steps * self.subsample_frames
            if n_obs_steps is not None else horizon
        )
        sampler = SequenceSampler(
            replay_buffer=replay_buffer,
            sequence_length=sampler_sequence_length,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)
        self._sampler_sequence_length = sampler_sequence_length
        
        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.abs_action = abs_action
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.use_legacy_normalizer = use_legacy_normalizer
        self.key_first_k = key_first_k
        self.keys = rgb_keys + lowdim_keys + ['action']

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.train_mask = self.val_mask
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self._sampler_sequence_length,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=val_set.train_mask,
            key_first_k=self.key_first_k,
            )
        # val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # action
        stat = array_to_stats(self.replay_buffer['action'])
        if self.abs_action:
            if stat['mean'].shape[-1] > 10:
                # dual arm
                this_normalizer = robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat)
            else:
                this_normalizer = robomimic_abs_action_only_normalizer_from_stat(stat)
            
            if self.use_legacy_normalizer:
                this_normalizer = normalizer_from_stat(stat)
        else:
            # already normalized
            this_normalizer = get_identity_normalizer_from_stat(stat)
        normalizer['action'] = this_normalizer

        # obs
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])

            if key.endswith('pos'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('quat'):
                # quaternion is in [-1,1] already
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith('qpos'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            else:
                raise RuntimeError('unsupported')
            normalizer[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer['action'])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        data = self._apply_subsample(data)

        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)

        obs_dict = dict()
        for key in self.rgb_keys:
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data[key][T_slice],-1,1
                ).astype(np.float32) / 255.
            # T,C,H,W
            del data[key]
        for key in self.lowdim_keys:
            obs_dict[key] = data[key][T_slice].astype(np.float32)
            del data[key]

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(data['action'].astype(np.float32))
        }
        return torch_data

    def _apply_subsample(self, data):
        """Reduce sampler output to length `horizon`:
          - obs keys: take first n_obs_steps*subsample_frames raw frames,
            then keep every subsample_frames-th frame → n_obs_steps tokens.
          - action: past = first n_obs_steps*subsample_frames frames
            subsampled (n_obs_steps actions); future = last (horizon-n_obs_steps)
            raw frames; concatenate.
        Handles both layouts produced by the two samplers we use here:
          flat   ({key: arr, ..., 'action': arr})  from SequenceSampler, and
          nested ({'obs': {key: arr, ...}, 'action': arr}) from
          ImprovedDatasetSampler.
        With subsample_frames=1 this is bit-identical to the un-subsampled
        path (action length = horizon, obs length = n_obs_steps).
        """
        if self.n_obs_steps is None:
            return data
        k = self.subsample_frames
        past_len_raw = self.n_obs_steps * k
        future_len = self.horizon - self.n_obs_steps
        obs_container = data['obs'] if isinstance(data.get('obs'), dict) else data
        for key in list(self.rgb_keys) + list(self.lowdim_keys):
            if key not in obs_container:
                continue
            arr = obs_container[key]
            past = arr[:past_len_raw]
            past = past[k - 1::k]
            obs_container[key] = past
        act = data['action']
        if future_len > 0:
            past_act = act[:past_len_raw][k - 1::k]
            future_act = act[-future_len:]
            data['action'] = np.concatenate([past_act, future_act], axis=0)
        else:
            data['action'] = act[:past_len_raw][k - 1::k]
        return data
    
class RobomimicReplayImageImprovedDataset(RobomimicReplayImageDataset):
    def __init__(self,
                 shape_meta: dict,
            dataset_path: str,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            abs_action=False,
            rotation_rep='rotation_6d', # ignored when abs_action=False
            use_legacy_normalizer=False,
            use_cache=False,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            # Variable context parameters
            min_obs_steps=None,
            training_mode='constant',  # 'constant', 'random', 'random_sprinkle', 'progressive'
            progressive_steps=1,
            random_sprinkle_prob=0.1,
            # Subsampling parameters (see parent)
            subsample_frames=1,
            subsampling_method='uniform',
                 ):
        super().__init__(
            shape_meta=shape_meta,
            dataset_path=dataset_path,
            horizon=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            n_obs_steps=n_obs_steps,
            abs_action=abs_action,
            rotation_rep=rotation_rep, # ignored when abs_action=False
            use_legacy_normalizer=use_legacy_normalizer,
            use_cache=use_cache,
            seed=seed,
            val_ratio=val_ratio,
            max_train_episodes=max_train_episodes,
            subsample_frames=subsample_frames,
            subsampling_method=subsampling_method,
        )

        # Variable context config
        self.training_mode = training_mode
        self.max_obs_steps = n_obs_steps
        self.min_obs_steps = min_obs_steps if min_obs_steps is not None else n_obs_steps
        self.progressive_steps = progressive_steps
        self.random_sprinkle_prob = random_sprinkle_prob
        self.training_step = 0

        del self.sampler

        self.sampler = ImprovedDatasetSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self._sampler_sequence_length,
            shape_meta=shape_meta,
            pad_before=pad_before,
            pad_after=pad_after,
            key_first_k=self.key_first_k,
            episode_mask=self.train_mask,
            subsample_frames=self.subsample_frames,
        )

        # Compatibility with workspace interface
        self.samplers = [self.sampler]
        self.replay_buffers = [self.replay_buffer]
        self.train_masks = [self.train_mask]
        self.val_masks = [self.val_mask]
        self.zarr_paths = [dataset_path]

    def get_num_datasets(self):
        return 1

    def get_sample_probabilities(self):
        import numpy as np
        return np.array([1.0])

    def get_num_episodes(self, index=None):
        return self.replay_buffer.n_episodes

    def get_validation_dataset(self, index=None):
        val_set = copy.copy(self)
        val_set.sampler = ImprovedDatasetSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self._sampler_sequence_length,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask,
            key_first_k=self.key_first_k,
            shape_meta=self.shape_meta,
            subsample_frames=self.subsample_frames,
            )
        val_set.train_mask = self.val_mask
        val_set.samplers = [val_set.sampler]
        return val_set

    def __len__(self):
        return len(self.sampler)

    def _get_obs_steps(self) -> int:
        """Get number of observation steps based on training mode."""
        import random as _random
        if self.training_mode == 'constant':
            return self.max_obs_steps
        elif self.training_mode == 'random':
            return torch.randint(self.min_obs_steps, self.max_obs_steps + 1, (1,)).item()
        elif self.training_mode == 'random_sprinkle':
            if _random.random() < self.random_sprinkle_prob:
                return torch.randint(self.min_obs_steps, self.max_obs_steps + 1, (1,)).item()
            else:
                return self.max_obs_steps
        elif self.training_mode == 'progressive':
            progress = min(1.0, self.training_step / max(1, self.progressive_steps))
            current_max = self.min_obs_steps + int(
                (self.max_obs_steps - self.min_obs_steps) * progress)
            current_max = min(current_max, self.max_obs_steps)
            if progress >= 1.0:
                if _random.random() < self.random_sprinkle_prob:
                    return torch.randint(self.min_obs_steps, self.max_obs_steps + 1, (1,)).item()
                else:
                    return self.max_obs_steps
            return torch.randint(self.min_obs_steps, current_max + 1, (1,)).item()
        else:
            raise ValueError(f"Unknown training_mode: {self.training_mode}")

    def set_training_step(self, step: int):
        """Update training step for progressive curriculum."""
        self.training_step = step

    def __getitem__(self, idx):
        data = self.sampler.sample_data(idx)
        data = self._apply_subsample(data)
        torch_data = dict_apply(data, torch.from_numpy)
        num_obs = self._get_obs_steps()
        torch_data['sample_metadata'] = {
            'num_obs_steps': num_obs,
            'max_obs_steps': self.max_obs_steps,
            'min_obs_steps': self.min_obs_steps,
        }
        return torch_data

def _convert_actions(raw_actions, abs_action, rotation_transformer):
    actions = raw_actions
    if abs_action:
        is_dual_arm = False
        if raw_actions.shape[-1] == 14:
            # dual arm
            raw_actions = raw_actions.reshape(-1,2,7)
            is_dual_arm = True

        pos = raw_actions[...,:3]
        rot = raw_actions[...,3:6]
        gripper = raw_actions[...,6:]
        rot = rotation_transformer.forward(rot)
        raw_actions = np.concatenate([
            pos, rot, gripper
        ], axis=-1).astype(np.float32)
    
        if is_dual_arm:
            raw_actions = raw_actions.reshape(-1,20)
        actions = raw_actions
    return actions


def _convert_robomimic_to_replay(store, shape_meta, dataset_path, abs_action, rotation_transformer, 
        n_workers=None, max_inflight_tasks=None):
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    if max_inflight_tasks is None:
        max_inflight_tasks = n_workers * 5

    # parse shape_meta
    rgb_keys = list()
    lowdim_keys = list()
    # construct compressors and chunks
    obs_shape_meta = shape_meta['obs']
    for key, attr in obs_shape_meta.items():
        shape = attr['shape']
        type = attr.get('type', 'low_dim')
        if type == 'rgb':
            rgb_keys.append(key)
        elif type == 'low_dim':
            lowdim_keys.append(key)
    
    root = zarr.group(store)
    data_group = root.require_group('data', overwrite=True)
    meta_group = root.require_group('meta', overwrite=True)

    with h5py.File(dataset_path) as file:
        # count total steps
        demos = file['data']
        episode_ends = list()
        prev_end = 0
        for i in range(len(demos)):
            demo = demos[f'demo_{i}']
            episode_length = demo['actions'].shape[0]
            episode_end = prev_end + episode_length
            prev_end = episode_end
            episode_ends.append(episode_end)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array('episode_ends', episode_ends, 
            dtype=np.int64, compressor=None, overwrite=True)

        # save lowdim data
        for key in tqdm(lowdim_keys + ['action'], desc="Loading lowdim data"):
            data_key = 'obs/' + key
            if key == 'action':
                data_key = 'actions'
            this_data = list()
            for i in range(len(demos)):
                demo = demos[f'demo_{i}']
                this_data.append(demo[data_key][:].astype(np.float32))
            this_data = np.concatenate(this_data, axis=0)
            if key == 'action':
                this_data = _convert_actions(
                    raw_actions=this_data,
                    abs_action=abs_action,
                    rotation_transformer=rotation_transformer
                )
                assert this_data.shape == (n_steps,) + tuple(shape_meta['action']['shape'])
            else:
                assert this_data.shape == (n_steps,) + tuple(shape_meta['obs'][key]['shape'])
            _ = data_group.array(
                name=key,
                data=this_data,
                shape=this_data.shape,
                chunks=this_data.shape,
                compressor=None,
                dtype=this_data.dtype
            )
        
        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx):
            try:
                zarr_arr[zarr_idx] = hdf5_arr[hdf5_idx]
                # make sure we can successfully decode
                _ = zarr_arr[zarr_idx]
                return True
            except Exception as e:
                return False
        
        with tqdm(total=n_steps*len(rgb_keys), desc="Loading image data", mininterval=1.0) as pbar:
            # one chunk per thread, therefore no synchronization needed
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = set()
                for key in rgb_keys:
                    data_key = 'obs/' + key
                    shape = tuple(shape_meta['obs'][key]['shape'])
                    c,h,w = shape
                    this_compressor = Jpeg2k(level=50)
                    img_arr = data_group.require_dataset(
                        name=key,
                        shape=(n_steps,h,w,c),
                        chunks=(1,h,w,c),
                        compressor=this_compressor,
                        dtype=np.uint8
                    )
                    for episode_idx in range(len(demos)):
                        demo = demos[f'demo_{episode_idx}']
                        hdf5_arr = demo['obs'][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                # limit number of inflight tasks
                                completed, futures = concurrent.futures.wait(futures, 
                                    return_when=concurrent.futures.FIRST_COMPLETED)
                                for f in completed:
                                    if not f.result():
                                        raise RuntimeError('Failed to encode image!')
                                pbar.update(len(completed))

                            zarr_idx = episode_starts[episode_idx] + hdf5_idx
                            futures.add(
                                executor.submit(img_copy, 
                                    img_arr, zarr_idx, hdf5_arr, hdf5_idx))
                completed, futures = concurrent.futures.wait(futures)
                for f in completed:
                    if not f.result():
                        raise RuntimeError('Failed to encode image!')
                pbar.update(len(completed))

    replay_buffer = ReplayBuffer(root)
    return replay_buffer

def normalizer_from_stat(stat):
    max_abs = np.maximum(stat['max'].max(), np.abs(stat['min']).max())
    scale = np.full_like(stat['max'], fill_value=1/max_abs)
    offset = np.zeros_like(stat['max'])
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale,
        offset=offset,
        input_stats_dict=stat
    )
