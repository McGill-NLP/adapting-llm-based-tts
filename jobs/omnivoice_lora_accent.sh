#!/usr/bin/env bash
#SBATCH --job-name=Omnivoice-Lora-Accent
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=250G
#SBATCH --time=6-00:00:00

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
# >>> Setup variables for this run

STAGE=1
STOP_STAGE=2

RUN_NAME="omnivoice-lora-accent"

# gpus allocated for job
GPU_IDS=$CUDA_VISIBLE_DEVICES
NUM_GPUS=1

# data files
TRAIN_JSONL="${SCRATCH}/omnivoice/data/train_accent.jsonl"
DEV_JSONL=""

# tokenization
TOKEN_DIR="${SLURM_TMPDIR}/tokens"
TOKENIZER_PATH="${SCRATCH}/higgs-audio-v2-tokenizer"

# configs
TRAIN_CONFIG="${HOME}/adapting-llm-based-tts/config/omnivoice-lora-accent.json"
DATA_CONFIG_SLURM="${SLURM_TMPDIR}/data_config.json"
DATA_CONFIG="${HOME}/adapting-llm-based-tts/config/omnivoice-data.json"

# checkpoints
OUTPUT_DIR="${SCRATCH}/omnivoice/exp/${RUN_NAME}/"
OUTPUT_DIR_SLURM="${SLURM_TMPDIR}/exp/${RUN_NAME}"

# -------------------------------------------------------
# >>> Setup data

# Stage 0: Make JSONL style data files
if [ ${STAGE} -le 0 ] && [ ${STOP_STAGE} -ge 0 ]; then
    source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

    echo "----- Creating JSONL datasets for train set -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/omnivoice_prepare_data.py \
        --input_file ${SCRATCH}/data/Agric_fatiu/train.csv \
        --input_file ${SCRATCH}/data/Agric_precious/train.csv \
        --input_file ${SCRATCH}/data/Civic_fatiu/train.csv \
        --input_file ${SCRATCH}/data/Civic_precious/train.csv \
        --output_file ${TRAIN_JSONL}

    deactivate
fi

# -------------------------------------------------------
# >>> Training

source ${SCRATCH}/omnivoice/OmniVoice/.venv/bin/activate

# Stage 1: Tokenize audio into WebDataset shards
if [ ${STAGE} -le 1 ] && [ ${STOP_STAGE} -ge 1 ]; then
    echo "----- Making directory to store tokens -----"
    mkdir -p ${TOKEN_DIR}

    echo "----- Tokenizing audio -----"
    for split_jsonl_path in ${TRAIN_JSONL} ${DEV_JSONL}; do
        if [ -z "${split_jsonl_path}" ]; then
            continue
        fi

        if [ "${split_jsonl_path}" = "${TRAIN_JSONL}" ]; then
            split="train"
        else
            split="dev"
        fi

        echo "  Tokenizing ${split} from ${split_jsonl_path}"

        python -m omnivoice.scripts.extract_audio_tokens \
            --input_jsonl "${split_jsonl_path}" \
            --tar_output_pattern "${TOKEN_DIR}/${split}/audios/shard-%06d.tar" \
            --jsonl_output_pattern "${TOKEN_DIR}/${split}/txts/shard-%06d.jsonl" \
            --tokenizer_path "${TOKENIZER_PATH}" \
            --nj_per_gpu 1 \
            --shuffle True

        echo "Manifest written to ${TOKEN_DIR}/${split}/data.lst"
    done
fi

# Stage 2: Fine-tune
if [ ${STAGE} -le 2 ] && [ ${STOP_STAGE} -ge 2 ]; then
    echo "----- Making log & checkpoint directories on slurm disk -----"
    mkdir -p ${OUTPUT_DIR_SLURM} 
    mkdir -p ${OUTPUT_DIR}

    cleanup() {
        echo "----- Copying files back to scratch -----"
        cp -a ${OUTPUT_DIR_SLURM}/. ${OUTPUT_DIR}
    }
    trap cleanup EXIT SIGTERM

    echo "----- Making data config file from manifest at ${TOKEN_DIR}/train/data.lst -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/omnivoice_setup_finetune.py \
        --train_manifest ${TOKEN_DIR}/train/data.lst \
        --data_config ${DATA_CONFIG} \
        --data_config_temp ${DATA_CONFIG_SLURM}

    echo "----- Fine-tuning -----"
    accelerate launch \
        --gpu_ids "${GPU_IDS}" \
        --num_processes ${NUM_GPUS} \
        -m omnivoice.cli.train \
        --train_config ${TRAIN_CONFIG} \
        --data_config ${DATA_CONFIG_SLURM} \
        --output_dir ${OUTPUT_DIR_SLURM}

    cleanup
fi

deactivate

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"
