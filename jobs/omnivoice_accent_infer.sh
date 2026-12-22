#!/usr/bin/env bash
#SBATCH --job-name=Infer-Accent
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=0-06:00:00

set -e

START_TIME=$SECONDS
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) starting on $(hostname) at $(date)"

# -------------------------------------------------------
# >>> Load modules

module load gcc/9.3.0
module load cuda/12.3.2

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "NVIDIA SMI:"
nvidia-smi

# -------------------------------------------------------
# >>> Setup environment variables

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${SCRATCH}/omnivoice/OmniVoice:${PYTHONPATH:-}

# -------------------------------------------------------
# >>> Inference

source ${SCRATCH}/omnivoice/OmniVoice/.venv/bin/activate

echo "----- Synthesizing accented audio: OmniVoice LoRA finetuned -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/omnivoice_infer.py \
	--output_dir ${SCRATCH}/omnivoice/inference/lora-accent \
    --lora_dir ${SCRATCH}/omnivoice/exp/omnivoice-lora-accent/checkpoint-950 \
	--input_file ${SCRATCH}/data/accent_test.csv \
	--ref_file ${SCRATCH}/data/accent_ref.csv

echo "----- Synthesizing accented audio: OmniVoice Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/omnivoice_infer.py \
	--output_dir ${SCRATCH}/omnivoice/inference/pretrained-accent \
	--input_file ${SCRATCH}/data/accent_test.csv \
	--ref_file ${SCRATCH}/data/accent_ref.csv

deactivate

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"

