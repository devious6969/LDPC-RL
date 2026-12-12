#!/bin/bash
#SBATCH -A research
#SBATCH -p u22
#SBATCH --qos=medium
#SBATCH -c 4
#SBATCH --mem-per-cpu=2900M
#SBATCH --time=2-00:00:00
#SBATCH --job-name=ppo
#SBATCH --output=PPO/logs/%x-%A_%a.out
# Usage (from ~/LDPC-RL): sbatch --array=0-6 PPO/job_ppo.sh   (array index = SNR in dB)
# Training and evaluation both checkpoint; resubmitting the same index resumes.
set -euo pipefail
module load u22/matlab/R2024a
cd ~/LDPC-RL
export SNRS=${SNRS:-$SLURM_ARRAY_TASK_ID}
export NWORK=$SLURM_CPUS_PER_TASK
matlab -batch "run('PPO/run_ppo.m')"
