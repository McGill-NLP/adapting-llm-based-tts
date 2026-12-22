#!/usr/bin/env bash
#SBATCH --job-name=PocketTTS-Ft
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00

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
export PYTHONPATH=${SCRATCH}/pocketTTS/pocket-tts:${PYTHONPATH}

# -------------------------------------------------------
# >>> Setup variables for this run

STAGE=1
STOP_STAGE=1

TOKENIZERS_DIR=${SCRATCH}/pocketTTS/tokenizers/
DATA_DIR=${SCRATCH}/pocketTTS/data/

# -------------------------------------------------------
# >>> Setup data

# Stage 0: Separate train and val set and make JSONL style data files
if [ ${STAGE} -le 0 ] && [ ${STOP_STAGE} -ge 0 ]; then
    source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

    echo "----- Separating train and val sets (Haitian Creole) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/separate_train_val.py \
        --input_file ${SCRATCH}/data/openbible-haitian-creole/train_aligned.csv \
        --val_percent 0.1 \
        
    echo "----- Separating train and val sets (Marathi) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/separate_train_val.py \
        --input_file ${SCRATCH}/data/openbible-marathi/train_aligned.csv \
        --val_percent 0.1 \
        
    echo "----- Separating train and val sets (Yoruba) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/separate_train_val.py \
        --input_file ${SCRATCH}/data/openbible-yoruba/train_aligned.csv \
        --val_percent 0.1 \
        
    echo "----- Creating JSONL datasets for train & val sets (Haitian Creole) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-haitian-creole/train_aligned_train.csv \
        --output_file ${DATA_DIR}/train_hat.jsonl
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-haitian-creole/train_aligned_val.csv \
        --output_file ${DATA_DIR}/val_hat.jsonl

    echo "----- Creating JSONL datasets for train & val sets (Marathi) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-marathi/train_aligned_train.csv \
        --output_file ${DATA_DIR}/train_mar.jsonl
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-marathi/train_aligned_val.csv \
        --output_file ${DATA_DIR}/val_mar.jsonl
        
    echo "----- Creating JSONL datasets for train & val sets (Yoruba) -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-yoruba/train_aligned_train.csv \
        --output_file ${DATA_DIR}/train_yor.jsonl
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/pocketTTS_prepare_data.py \
        --input_file ${SCRATCH}/data/openbible-yoruba/train_aligned_val.csv \
        --output_file ${DATA_DIR}/val_yor.jsonl

    deactivate
fi

# -------------------------------------------------------
# >>> Training

# Stage 1: Train tokenizer
if [ ${STAGE} -le 1 ] && [ ${STOP_STAGE} -ge 1 ]; then
    source ${SCRATCH}/pocketTTS/pocket-tts/.venv/bin/activate

    echo "Training tokenizer for Haitian"
    python -m training.scripts.train_tokenizer ${TOKENIZERS_DIR}/Haitian \
        ${DATA_DIR}/train_hat.jsonl ${DATA_DIR}/val_hat.jsonl

    echo "Training tokenizer for Marathi"
    python -m training.scripts.train_tokenizer ${TOKENIZERS_DIR}/Marathi \
        ${DATA_DIR}/train_mar.jsonl ${DATA_DIR}/val_mar.jsonl

    echo "Training tokenizer for Yoruba"
    python -m training.scripts.train_tokenizer ${TOKENIZERS_DIR}/Yoruba \
        ${DATA_DIR}/train_yor.jsonl ${DATA_DIR}/val_yor.jsonl

    deactivate
fi

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"
