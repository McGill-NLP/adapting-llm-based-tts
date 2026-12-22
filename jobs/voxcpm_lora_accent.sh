#!/usr/bin/env bash
#SBATCH --job-name=Voxcpm-Lora-Accent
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

# -------------------------------------------------------
# >>> Setup variables for this run

STAGE=1
STOP_STAGE=1

RUN_NAME="lora-accent"

# gpus allocated for job
NUM_GPUS=1

# models
PRETRAINED_PATH=${SCRATCH}/voxcpm/models/VoxCPM2

# data directories
DATA_TAR=${SCRATCH}/data/accent_data.tar
DATA_DIR_SLURM=${SLURM_TMPDIR}/data

# data files
TRAIN_JSONL=${SCRATCH}/voxcpm/data/train-accent.jsonl
TRAIN_JSONL_SLURM=${SLURM_TMPDIR}/train-accent.jsonl

# config files
CONFIG=${HOME}/adapting-llm-based-tts/config/voxcpm-lora-accent.yaml
CONFIG_SLURM=${SLURM_TMPDIR}/voxcpm-lora-accent.yaml

# checkpoints
LOG_DIR_SLURM=${SLURM_TMPDIR}/voxcpm/logs/${RUN_NAME}
LOG_DIR=${SCRATCH}/voxcpm/logs/${RUN_NAME}
CHECKPOINT_DIR_SLURM=${SLURM_TMPDIR}/voxcpm/checkpoints/${RUN_NAME}
CHECKPOINT_DIR=${SCRATCH}/voxcpm/checkpoints/${RUN_NAME}

# -------------------------------------------------------
# >>> Setup data

# Stage 0: Make JSONL style data files
if [ ${STAGE} -le 0 ] && [ ${STOP_STAGE} -ge 0 ]; then
    source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

    echo "----- Creating JSONL datasets for train set -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/voxcpm_prepare_data.py \
        --input_file ${SCRATCH}/data/Agric_fatiu/train.csv \
        --input_file ${SCRATCH}/data/Agric_precious/train.csv \
        --input_file ${SCRATCH}H}/data/Civic_fatiu/train.csv \
        --input_file ${SCRATCH}H}/data/Civic_precious/train.csv \
        --ref_file ${SCRATCH}/data/Agric_fatiu/reference_audios.csv \
        --ref_file ${SCRATCH}/data/Agric_precious/reference_audios.csv \
        --ref_file ${SCRATCH}/data/Civic_fatiu/reference_audios.csv \
        --ref_file ${SCRATCH}/data/Civic_precious/reference_audios.csv \
        --ref_percent 0.3 \
        --output_file ${TRAIN_JSONL}

    deactivate
fi

# -------------------------------------------------------
# >>> Training

# Stage 1: Fine-tuning
if [ ${STAGE} -le 1 ] && [ ${STOP_STAGE} -ge 1 ]; then
    source ${SCRATCH}/voxcpm/VoxCPM/.venv/bin/activate

    echo "----- Making directories on slurm disk -----"
    mkdir -p ${DATA_DIR_SLURM}
    mkdir -p ${CHECKPOINT_DIR_SLURM}
    mkdir -p ${LOG_DIR_SLURM}

    echo "----- Making directories on scratch -----"
    if [ -d $CHECKPOINT_DIR ]; then
        cp -a ${CHECKPOINT_DIR}/. ${CHECKPOINT_DIR_SLURM}
    else
        mkdir -p ${CHECKPOINT_DIR}
    fi

    if [ -d $LOG_DIR ]; then
        cp -a ${LOG_DIR}/. ${LOG_DIR_SLURM}
    else
        mkdir -p ${LOG_DIR}
    fi

    echo "----- Copying data -----"
    tar -xf ${DATA_TAR} -C ${DATA_DIR_SLURM}

    cleanup() {
        echo "----- Copying checkpoints and logs back -----"
        cp -a ${CHECKPOINT_DIR_SLURM}/. ${CHECKPOINT_DIR}
        cp -a ${LOG_DIR_SLURM}/. ${LOG_DIR}
    }
    trap cleanup EXIT SIGTERM

    echo "----- Modifying JSONL and config for slurm directory -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/voxcpm_setup_finetune.py \
        --train_jsonl ${TRAIN_JSONL} \
        --train_jsonl_temp ${TRAIN_JSONL_SLURM} \
        --config ${CONFIG} \
        --config_temp ${CONFIG_SLURM} \
        --old_data_dir ${SCRATCH} \
        --new_data_dir ${SLURM_TMPDIR} \
        --model_dir ${PRETRAINED_PATH} \
        --log_dir ${LOG_DIR_SLURM} \
        --checkpoint_dir ${CHECKPOINT_DIR_SLURM}

    echo "Modified JSONL and config paths:"
    head -n 5 ${TRAIN_JSONL_SLURM} 

    echo "----- Run finetune -----"
    srun torchrun --nproc-per-node=${NUM_GPUS} \
        ${SCRATCH}/voxcpm/VoxCPM/scripts/train_voxcpm_finetune.py \
        --config_path ${CONFIG_SLURM}

    deactivate

    cleanup
fi

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"

