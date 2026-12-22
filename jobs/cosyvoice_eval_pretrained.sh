#!/usr/bin/env bash
#SBATCH --job-name=CosyVoice-Eval-Pretrained
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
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

# -------------------------------------------------------
# >>> Evaluation

source ${SCRATCH}/eval-tts/.venv/bin/activate

echo "----- Evaluating Yoruba: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/evaluate.py \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-yoruba/inference.csv \
    --output_file ${SCRATCH}/cosyvoice/inference/pretrained-yoruba/evaluated.csv \
    --metrics "utmos" "wer" \
    --system_name "cosyvoice" \
    --asr-lang "yor_Latn"

echo "----- Evaluating Haitian Creole: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/evaluate.py \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-haitian-creole/inference.csv \
    --output_file ${SCRATCH}/cosyvoice/inference/pretrained-haitian-creole/evaluated.csv \
    --metrics "utmos" "wer" \
    --system_name "cosyvoice" \
    --asr-lang "hat_Latn"

echo "----- Evaluating Marathi: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/evaluate.py \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-marathi/inference.csv \
    --output_file ${SCRATCH}/cosyvoice/inference/pretrained-marathi/evaluated.csv \
    --metrics "utmos" "wer" \
    --system_name "cosyvoice" \
    --asr-lang "mar_Deva"

deactivate

# -------------------------------------------------------
# >>> Summarize

source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

echo "----- Summarizing results -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/analyze.py \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-haitian-creole/evaluated.csv Haitian \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-marathi/evaluated.csv Marathi \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-yoruba/evaluated.csv Yoruba \
    --output_file ${HOME}/adapting-llm-based-tts/results/cosyvoice_pretrained_results.csv \
    --columns "cosyvoice_wer" "cosyvoice_utmos"

deactivate

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"
