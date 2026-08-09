from typing import Optional
from unittest import result
import numpy as np
import numba
import time
from diffusion_policy.common.replay_buffer import ReplayBuffer


@numba.jit(nopython=True)
def create_indices(
    episode_ends:np.ndarray, sequence_length:int, 
    episode_mask: np.ndarray,
    pad_before: int=0, pad_after: int=0,
    debug:bool=True) -> np.ndarray:
    episode_mask.shape == episode_ends.shape        
    pad_before = min(max(pad_before, 0), sequence_length-1)
    pad_after = min(max(pad_after, 0), sequence_length-1)

    indices = list()
    for i in range(len(episode_ends)):
        if not episode_mask[i]:
            # skip episode
            continue
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i-1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx
        
        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after
        
        # range stops one idx before end
        for idx in range(min_start, max_start+1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx+sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx+start_idx)
            end_offset = (idx+sequence_length+start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            if debug:
                assert(start_offset >= 0)
                assert(end_offset >= 0)
                assert (sample_end_idx - sample_start_idx) == (buffer_end_idx - buffer_start_idx)
            indices.append([
                buffer_start_idx, buffer_end_idx, 
                sample_start_idx, sample_end_idx])
    indices = np.array(indices)
    return indices


def get_val_mask(n_episodes, val_ratio, seed=0):
    val_mask = np.zeros(n_episodes, dtype=bool)
    if val_ratio <= 0:
        return val_mask

    # have at least 1 episode for validation, and at least 1 episode for train
    n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes-1)
    rng = np.random.default_rng(seed=seed)
    val_idxs = rng.choice(n_episodes, size=n_val, replace=False)
    val_mask[val_idxs] = True
    return val_mask


def downsample_mask(mask, max_n, seed=0):
    # subsample training data
    train_mask = mask
    if (max_n is not None) and (np.sum(train_mask) > max_n):
        n_train = int(max_n)
        curr_train_idxs = np.nonzero(train_mask)[0]
        rng = np.random.default_rng(seed=seed)
        train_idxs_idx = rng.choice(len(curr_train_idxs), size=n_train, replace=False)
        train_idxs = curr_train_idxs[train_idxs_idx]
        train_mask = np.zeros_like(train_mask)
        train_mask[train_idxs] = True
        assert np.sum(train_mask) == n_train
    return train_mask

class SequenceSampler:
    def __init__(self, 
        replay_buffer: ReplayBuffer, 
        sequence_length:int,
        pad_before:int=0,
        pad_after:int=0,
        keys=None,
        key_first_k=dict(),
        episode_mask: Optional[np.ndarray]=None,
        ):
        """
        key_first_k: dict str: int
            Only take first k data from these keys (to improve perf)
        """

        super().__init__()
        assert(sequence_length >= 1)
        if keys is None:
            keys = list(replay_buffer.keys())
        
        episode_ends = replay_buffer.episode_ends[:]
        if episode_mask is None:
            episode_mask = np.ones(episode_ends.shape, dtype=bool)

        if np.any(episode_mask):
            indices = create_indices(episode_ends, 
                sequence_length=sequence_length, 
                pad_before=pad_before, 
                pad_after=pad_after,
                episode_mask=episode_mask
                )
        else:
            indices = np.zeros((0,4), dtype=np.int64)

        # (buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx)
        self.indices = indices 
        self.keys = list(keys) # prevent OmegaConf list performance problem
        self.sequence_length = sequence_length
        self.replay_buffer = replay_buffer
        self.key_first_k = key_first_k
    
    def __len__(self):
        return len(self.indices)
        
    def sample_sequence(self, idx):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx \
            = self.indices[idx]
        result = dict()
        for key in self.keys:
            input_arr = self.replay_buffer[key]
            # performance optimization, avoid small allocation if possible
            if key not in self.key_first_k:
                sample = input_arr[buffer_start_idx:buffer_end_idx]
            else:
                # performance optimization, only load used obs steps
                n_data = buffer_end_idx - buffer_start_idx
                k_data = min(self.key_first_k[key], n_data)
                # fill value with Nan to catch bugs
                # the non-loaded region should never be used
                sample = np.full((n_data,) + input_arr.shape[1:], 
                    fill_value=np.nan, dtype=input_arr.dtype)
                try:
                    sample[:k_data] = input_arr[buffer_start_idx:buffer_start_idx+k_data]
                except Exception as e:
                    import pdb; pdb.set_trace()
            data = sample
            if (sample_start_idx > 0) or (sample_end_idx < self.sequence_length):
                data = np.zeros(
                    shape=(self.sequence_length,) + input_arr.shape[1:],
                    dtype=input_arr.dtype)
                if sample_start_idx > 0:
                    data[:sample_start_idx] = sample[0]
                if sample_end_idx < self.sequence_length:
                    data[sample_end_idx:] = sample[-1]
                data[sample_start_idx:sample_end_idx] = sample
            result[key] = data
        return result


class ImprovedDatasetSampler(SequenceSampler):
    def __init__(self,
                 replay_buffer: ReplayBuffer,
                sequence_length:int,
                shape_meta: dict,
                pad_before:int=0,
                pad_after:int=0,
                keys=None,
                key_first_k=dict(),
                episode_mask: Optional[np.ndarray]=None,
                subsample_frames:int=1,
                 ):
        super().__init__(
            replay_buffer=replay_buffer,
            sequence_length=sequence_length,
            pad_before=pad_before,
            pad_after=pad_after,
            keys=keys,
            key_first_k=key_first_k,
            episode_mask=episode_mask,
        )

        self.shape_meta = shape_meta
        self.obs_dict_keys = shape_meta['obs'].keys()
        self.rgb_keys = [key for key in self.obs_dict_keys if shape_meta['obs'][key]['type'] == 'rgb']
        self.data_dict_keys = [key for key in self.keys if key not in self.obs_dict_keys]
        # === subsample fast-read (long_square only) ===
        # When subsample_frames (K) > 1 the dataset only keeps every K-th raw obs
        # frame (indices K-1, 2K-1, ...), yet the original loader reads the whole
        # contiguous `key_first_k` block (K * n_obs frames) and throws ~(K-1)/K of
        # it away. For RGB keys — chunked 1-frame-per-chunk — that means
        # decompressing K x more image chunks than needed. When K>1 we instead read
        # ONLY the strided frames that survive `_apply_subsample`, producing a
        # byte-identical array at those consumed positions (everything else is left
        # as the original NaN->dtype fill, which downstream never reads).
        self.subsample_frames = int(subsample_frames)

    def _read_subsampled_rgb(self, input_arr, first_k,
                             buffer_start_idx, buffer_end_idx,
                             sample_start_idx, sample_end_idx):
        """Fast path for RGB obs keys when subsample_frames > 1.

        Reconstructs, at exactly the strided positions that `_apply_subsample`
        will pick (range(K-1, first_k, K)), the same values the original
        contiguous-read + pad logic would have produced — but reads only those
        (deduplicated) frames from zarr instead of the full `first_k` block.
        All other positions are left as NaN (== 0 after the uint8 cast), matching
        the original fill for never-read regions.
        """
        K = self.subsample_frames
        seq_len = self.sequence_length
        n_data = buffer_end_idx - buffer_start_idx
        k_data = min(first_k, n_data)
        # Positions consumed by dataset._apply_subsample: arr[:first_k][K-1::K]
        positions = range(K - 1, first_k, K)
        # Map each consumed output position p -> relative buffer index j, mirroring
        # the original padded `data` array:
        #   p < sample_start_idx            -> sample[0]        (j = 0)
        #   sample_start_idx <= p < end     -> sample[p - sstart](j = p - sstart)
        #   p >= sample_end_idx             -> sample[-1]       (j = n_data - 1)
        # A value is real only when 0 <= j < k_data; otherwise it stays NaN.
        pj = []
        for p in positions:
            if p < sample_start_idx:
                j = 0
            elif p < sample_end_idx:
                j = p - sample_start_idx
            else:
                j = n_data - 1
            if 0 <= j < k_data:
                pj.append((p, j))
        data = np.full((seq_len,) + input_arr.shape[1:],
                       fill_value=np.nan, dtype=input_arr.dtype)
        if pj:
            # Deduplicate absolute frame indices; each read is a contiguous
            # single-frame slice (== one zarr chunk), safe across zarr versions.
            frame_cache = dict()
            for _, j in pj:
                a = buffer_start_idx + j
                if a not in frame_cache:
                    frame_cache[a] = input_arr[a:a + 1][0]
            for p, j in pj:
                data[p] = frame_cache[buffer_start_idx + j]
        return data

    def sample_data(self, idx, key_first_k_override=None):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx \
            = self.indices[idx]
        datagram = dict()
        datagram['obs'] = dict()
        if key_first_k_override is not None:
            key_first_k_to_use = key_first_k_override
        else:
            key_first_k_to_use = self.key_first_k

        for key in self.keys:
            input_arr = self.replay_buffer[key]
            use_fast_rgb = (self.subsample_frames > 1
                            and key in self.rgb_keys
                            and key in key_first_k_to_use)
            if use_fast_rgb:
                # strided read: only the frames _apply_subsample will keep
                data = self._read_subsampled_rgb(
                    input_arr, key_first_k_to_use[key],
                    buffer_start_idx, buffer_end_idx,
                    sample_start_idx, sample_end_idx)
            else:
                # performance optimization, avoid small allocation if possible
                if key not in key_first_k_to_use:
                    sample = input_arr[buffer_start_idx:buffer_end_idx]
                else:
                    # performance optimization, only load used obs steps
                    n_data = buffer_end_idx - buffer_start_idx
                    k_data = min(key_first_k_to_use[key], n_data)
                    # fill value with Nan to catch bugs
                    # the non-loaded region should never be used
                    sample = np.full((n_data,) + input_arr.shape[1:],
                        fill_value=np.nan, dtype=input_arr.dtype)
                    try:
                        sample[:k_data] = input_arr[buffer_start_idx:buffer_start_idx+k_data]
                    except Exception as e:
                        import pdb; pdb.set_trace()
                data = sample
                if (sample_start_idx > 0) or (sample_end_idx < self.sequence_length):
                    data = np.zeros(
                        shape=(self.sequence_length,) + input_arr.shape[1:],
                        dtype=input_arr.dtype)
                    if sample_start_idx > 0:
                        data[:sample_start_idx] = sample[0]
                    if sample_end_idx < self.sequence_length:
                        data[sample_end_idx:] = sample[-1]
                    data[sample_start_idx:sample_end_idx] = sample
            if key == 'state':
                    datagram['obs']['agent_pos'] = data.astype(np.float32)
            elif key in self.rgb_keys:
                datagram['obs'][key] = data.astype(np.uint8)
            elif key in self.obs_dict_keys:
                datagram['obs'][key] = data.astype(np.float32)
            elif key == 'target':
                datagram['target'] = data[0].astype(np.float32)
            else:
                datagram[key] = data.astype(np.float32)
            if key == 'action':
                datagram['action'] = data.astype(np.float32)
        return datagram


class VariableDatasetSampler(ImprovedDatasetSampler):
    """
    Dataset sampler that can dynamically adjust observation loading based on requested num_obs_steps.
    This avoids loading full n_obs_steps and then truncating - instead loads only what's needed.
    """
    def __init__(self,
                 replay_buffer, 
                 sequence_length: int,
                 shape_meta: dict,
                 max_obs_steps: int,
                 horizon: int,
                 pad_before: int = 0,
                 pad_after: int = 0,
                 keys: list = None,
                 episode_mask = None, 
                 ):
        # Initialize parent without key_first_k - we'll set it dynamically
        super().__init__(
            replay_buffer=replay_buffer, 
            sequence_length=sequence_length,
            shape_meta=shape_meta,
            pad_before=pad_before,
            pad_after=pad_after,
            keys=keys,
            key_first_k=dict(),  # Empty initially - set dynamically
            episode_mask=episode_mask,
        )
        
        self.max_obs_steps = max_obs_steps
        self.horizon = horizon
        self.base_keys = keys or list(replay_buffer.keys())
    
    def sample_data_with_obs_steps(self, idx: int, num_obs_steps: int):
        """
        Sample data with specific number of observation steps.
        Simple approach: Use parent sampler for full data, then limit observations manually.
        
        Args:
            idx: Sample index
            num_obs_steps: Number of observation steps to use
            
        Returns:
            Data dict with exactly num_obs_steps observations and full horizon actions
        """
        # Use parent sampler to get full data (this handles all the complex episode boundary logic)
        full_data = self.sample_data(idx)
        
        # Now manually limit observations and ensure proper NaN padding
        result = {
            'obs': {},
            'action': full_data['action'],  # Keep full horizon
            'target': full_data['target']   # Keep target
        }
        
        # Process observations: keep num_obs_steps, pad rest with NaN
        for key, value in full_data['obs'].items():
            # Create new array filled with NaN (always float32)
            obs_data = np.full(value.shape, fill_value=np.nan, dtype=np.float32)
            
            # Fill first num_obs_steps with actual data
            obs_data[:num_obs_steps] = value[:num_obs_steps].astype(np.float32)
            
            result['obs'][key] = obs_data
            
        return result