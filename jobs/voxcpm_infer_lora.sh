#!/usr/bin/env bash
#SBATCH --job-name=Voxcpm-Infer-Lora-Multilingual
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=0-12:00:00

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
export PYTHONPATH=${SCRATCH}/voxcpm/VoxCPM:${PYTHONPATH:-}

# -------------------------------------------------------
# >>> Inference

source ${SCRATCH}/voxcpm/VoxCPM/.venv/bin/activate

echo "----- Synthesizing Yoruba audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/voxcpm_infer.py \
	--output_dir ${SCRATCH}/voxcpm/inference/lora-yoruba \
	--input_file ${SCRATCH}/data/openbible-yoruba/test.csv \
	--ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
	--lora_dir ${SCRATCH}/voxcpm/checkpoints/yor-hat-mar-lora-2/step_0047000/

echo "----- Synthesizing Haitian Creole audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/voxcpm_infer.py \
	--output_dir ${SCRATCH}/voxcpm/inference/lora-haitian-creole \
	--input_file ${SCRATCH}/data/openbible-haitian-creole/test.csv \
	--ref_file ${SCRATCH}/data/openbible-haitian-creole/reference_audios.csv \
	--lora_dir ${SCRATCH}/voxcpm/checkpoints/yor-hat-mar-lora-2/step_0047000/

echo "----- Synthesizing Marathi audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/voxcpm_infer.py \
	--output_dir ${SCRATCH}/voxcpm/inference/lora-marathi \
	--input_file ${SCRATCH}/data/openbible-marathi/test.csv \
	--ref_file ${SCRATCH}/data/openbible-marathi/reference_audios.csv \
	--lora_dir ${SCRATCH}/voxcpm/checkpoints/yor-hat-mar-lora-2/step_0047000/

deactivate

# -------------------------------------------------------
# >>> Sample audios

source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

echo "----- Sampling Haitian Creole audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-haitian-creole/test.csv \
    --ref_file ${SCRATCH}/data/openbible-haitian-creole/reference_audios.csv \
    --input_file ${SCRATCH}/voxcpm/inference/lora-haitian-creole/inference.csv \
    --output_dir ${HOME}/voxcpm_loraFinetuned_lowLR_multilingual/ \
    --prefix haitianCreole \
    --indices 10 20

echo "----- Sampling Marathi audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-marathi/test.csv \
    --ref_file ${SCRATCH}/data/openbible-marathi/reference_audios.csv \
    --input_file ${SCRATCH}/voxcpm/inference/lora-marathi/inference.csv \
    --output_dir ${HOME}/voxcpm_loraFinetuned_lowLR_multilingual/ \
    --prefix marathi \
    --indices 10 20

echo "----- Sampling Yoruba audio: LoRA finetuned multilingual -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --input_file ${SCRATCH}/voxcpm/inference/lora-yoruba/inference.csv \
    --output_dir ${HOME}/voxcpm_loraFinetuned_lowLR_multilingual/ \
    --prefix yoruba \
    --indices 10 20

deactivate

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"

