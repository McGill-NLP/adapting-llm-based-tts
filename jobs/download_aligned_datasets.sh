#!/bin/bash
#SBATCH --job-name=Download-Aligned-Datasets
#SBATCH --partition=main-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-01:00:00

set -e

START_TIME=$(date +%s)
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) starting on $(hostname) at $(date)"

# -------------------------------------------------------
# >>> Setup variables

# Can put HF_TOKEN and HF_HOME here if needed

# -------------------------------------------------------
# >>> Download data from huggingface (online)

source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

echo "----- Downloading OpenBibleTTS Yoruba dataset -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/download_aligned_data.py \
 --subset_name Yoruba \
 --subset_language yor \
 --output_dir ${SCRATCH}/data/openbible-yoruba

echo "----- Downloading OpenBibleTTS Haitian Creole dataset -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/download_aligned_data.py \
 --subset_name "Haitian Creole" \
 --subset_language hat \
 --output_dir ${SCRATCH}/data/openbible-haitian-creole

echo "----- Downloading OpenBibleTTS Marathi dataset -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/download_aligned_data.py \
 --subset_name Marathi \
 --subset_language mar \
 --output_dir ${SCRATCH}/data/openbible-marathi

deactivate

# -------------------------------------------------------

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"
