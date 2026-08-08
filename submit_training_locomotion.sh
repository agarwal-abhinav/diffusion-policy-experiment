#!/bin/bash

#SBATCH --job-name=train_lcp_dit
#SBATCH --time=60:00:00 
#SBATCH --cpus-per-task=20 
#SBATCH --mem=100G 
#SBATCH --output=submit_training_locomotion.sh.log-%j
#SBATCH --account=locomotion 
#SBATCH --partition=locomotion-h200 
#SBATCH --qos=locomotion-main
#SBATCH --gres=gpu:1

# name for long context pushing: 2_mode_80_obs_d_24
# name for long context grasping: gr_d_12_obs_24
# Initialize and Load Modules
echo "[submit_training.sh] Loading modules and virtual environment"

echo "NODE: $SLURMD_NODENAME"
echo "JOB:  $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# Exporting home directory, sourcing conda, and activating conda environment 
# currently home is set to where it should be and python is installed in scratch 
# porting this python to new home is the next goal 
export HOME=/data/locomotion/abhi_ag/
source /data/locomotion/abhi_ag/miniconda3/etc/profile.d/conda.sh

# activate the conda environment 
conda activate gcs-diffusion-training
export PYTHONNOUSERSITE=1

# Set wandb to offline since Supercloud has no internet access
# echo "[submit_training.sh] Setting wandb to offline"
# wandb offline

# Export date, time, environment variables
DATE=`date +"%Y.%m.%d"`
TIME=`date +"%H.%M.%S"`
export HYDRA_FULL_ERROR=1

echo "[submit_training.sh] Running training code..."
echo "[submit_training.sh] Date: $DATE"
echo "[submit_training.sh] Time: $TIME"


# CONFIG_DIR=config/iros/long_context_grasping/variable_context/two_modes_diff_center_diff_return/data_24/
# CONFIG_NAME=variable_progressive_resnet_npast8.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_grasping/variable_context/two_modes_diff_center_diff_return/data_24/variable_progressive_resnet_npast8

# CONFIG_DIR=config/iros/long_context_grasping/variable_context_ablation/two_modes_diff_center_diff_return/data_12
# CONFIG_NAME=prog_min8_max48_cur50k.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_grasping/variable_context_ablation/two_modes_diff_center_diff_return/data_12/prog_min8_max48_cur50k

# CONFIG_DIR=config/iros/long_context_planar_pushing/limited_past/unet_cross_attention/two_modes/data_48/mode_4_0
# CONFIG_NAME=8_obs_no_past.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_planar_pushing/limited_past/unet_cross_attention/two_modes/data_48/mode_4_0/8_obs_no_past

# CONFIG_DIR=config/iros/long_context_planar_pushing/variable_context/two_modes/data_24/mode_4_0
# CONFIG_NAME=variable_progressive_resnet_npast16.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_planar_pushing/variable_context/two_modes/data_24/mode_4_0/variable_progressive_resnet_npast16

# CONFIG_DIR=config/iros/robomimic/square/limited_past/unet_cross_attention/data_50
# CONFIG_NAME=20_obs_no_past.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/robomimic/square/limited_past/unet_cross_attention/data_50/20_obs_no_past

# CONFIG_DIR=config/iros/robomimic/square/dit_cross_attention/data_50
# CONFIG_NAME=20_obs.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/robomimic/square/dit_cross_attention/data_50/20_obs

# CONFIG_DIR=config/iros/long_context_planar_pushing/data_experiments/unet_cross_attention/two_modes/data_48/mode_4_0
# CONFIG_NAME=80_obs_frozen_resnet_init_from_4obs.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_planar_pushing/data_experiments/unet_cross_attention/two_modes/data_48/mode_4_0/80_obs_frozen_resnet_init_from_4obs

# CONFIG_DIR=config/iros/long_context_grasping/variable_context_ablation/two_modes_diff_center_diff_return/data_12
# CONFIG_NAME=prog_min8_max48_cur50k.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_grasping/variable_context_ablation/two_modes_diff_center_diff_return/data_12/prog_min8_max48_cur50k

# CONFIG_DIR=config/iros/robomimic/square/limited_past/unet_cross_attention/data_50
# CONFIG_NAME=20_obs_no_past_frozen_resnet.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/robomimic/square/limited_past/unet_cross_attention/data_50/20_obs_no_past_frozen_resnet

# CONFIG_DIR=config/iros/long_context_planar_pushing/limited_past/unet_cross_attention/two_modes/data_48/mode_4_0/
# CONFIG_NAME=80_obs_no_past_frozen_resnet.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/long_context_planar_pushing/limited_past/unet_cross_attention/two_modes/data_48/mode_4_0/80_obs_no_past_frozen_resnet

# CONFIG_DIR=config/iros/hardware_block/variable_context
# CONFIG_NAME=variable_random_sprinkle_resnet_npast8.yaml
# HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/hardware_block/variable_context/variable_random_sprinkle_resnet_npast8

CONFIG_DIR=config/iros/hardware_marshmallow/variable_context
CONFIG_NAME=variable_random_sprinkle_resnet_npast8.yaml
HYDRA_RUN_DIR=/data/locomotion/abhi_ag/workspace/diffusion-policy-experiment/data/outputs/iros/hardware_marshmallow/variable_context/variable_random_sprinkle_resnet_npast8

python train.py --config-dir=$CONFIG_DIR --config-name=$CONFIG_NAME \
	hydra.run.dir=$HYDRA_RUN_DIR
