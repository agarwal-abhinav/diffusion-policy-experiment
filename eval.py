"""
Usage:
python eval.py --checkpoint data/image/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt -o data/pusht_eval_output
"""

import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json
import numpy as np
from omegaconf import OmegaConf
from diffusion_policy.workspace.base_workspace import BaseWorkspace


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('-f', '--force', is_flag=True, default=False, help='Overwrite output_dir without prompting')
@click.option('--ptp-samples', 'ptp_samples', type=int, default=1, show_default=True,
              help='LDP-PTP test-time selection: number of action samples to draw per '
                   'step; pick the one whose predicted past best matches executed past. '
                   '1 disables (single deterministic sample, original behavior).')
def main(checkpoint, output_dir, device, force, ptp_samples):
    if os.path.exists(output_dir):
        if force:
            import shutil
            shutil.rmtree(output_dir)
        else:
            click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # load checkpoint
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cfg.task.env_runner.n_test = 200
    cfg.task.env_runner.n_obs_steps = cfg.n_obs_steps
    # Optional LDP-PTP test-time selection; only takes effect when > 1.
    if ptp_samples != 1:
        OmegaConf.update(cfg, "task.env_runner.ptp_n_samples", ptp_samples, force_add=True)
    # When the policy was trained with a frozen / pretrained obs_encoder, the
    # cfg points at a `.pth` file that may not exist on the eval machine.
    # At eval time the encoder weights come from the checkpoint via
    # `workspace.load_payload`, so skip the file load via this flag. The key
    # is not always present in the saved cfg, so use OmegaConf.update with
    # force_add=True to insert it.
    OmegaConf.update(cfg, "policy.inference_loading", True, force_add=True)
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload,
        exclude_keys=['checkpoint_managers', 'optimizer', 'scaler'],
        include_keys=None)
    
    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model
    
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    
    # run eval
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)
    runner_log = env_runner.run(policy)
    
    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.sdk.data_types.video.Video):
            json_log[key] = value._path
        else:
            json_log[key] = value
    out_path = os.path.join(output_dir, 'eval_log.json')
    json.dump(json_log, open(out_path, 'w'), indent=2, sort_keys=True, default=_json_default)

if __name__ == '__main__':
    main()
