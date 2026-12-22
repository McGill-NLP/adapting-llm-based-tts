#!/usr/bin/env bash
#SBATCH --job-name=Cosyvoice-Ft-Haitian
#SBATCH --nodes=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=6-00:00:00

set -e

START_TIME=$SECONDS
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) starting on $(hostname) at $(date)"

# -------------------------------------------------------
# >>> Load environment modules

module load gcc/9.3.0
module load cuda/11.8

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "NVIDIA SMI:"
nvidia-smi

# -------------------------------------------------------
# >>> Setup environment variables

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${SCRATCH}/cosyvoice/CosyVoice:${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS:${PYTHONPATH:-}
export PYTHONIOENCODING=UTF-8

# -------------------------------------------------------
# >>> Setup variables for this run

STAGE=1
STOP_STAGE=5

RUN_NAME="ft-hat"

# number of gpus allocated for job
NUM_GPUS=1

# models
PRETRAINED_MODEL_DIR=${SCRATCH}/cosyvoice/models/CosyVoice3
FINAL_MODEL_DIR=${SCRATCH}/cosyvoice/models/${RUN_NAME}

# data directories
TRAIN_DATA_DIR=${SCRATCH}/cosyvoice/data/train-hat
DEV_DATA_DIR=${SCRATCH}/cosyvoice/data/dev-hat

# configs
CONFIG=${HOME}/adapting-llm-based-tts/config/cosyvoice-ft.yaml

# checkpoints
CHECKPOINT_DIR_SLURM=${SLURM_TMPDIR}/cosyvoice/checkpoints/${RUN_NAME}
CHECKPOINT_DIR=${SCRATCH}/cosyvoice/checkpoints/${RUN_NAME}
LOG_DIR_SLURM=${SLURM_TMPDIR}/cosyvoice/logs/${RUN_NAME}
LOG_DIR=${SCRATCH}/cosyvoice/logs/${RUN_NAME}

# export - cannot be greater than # epochs trained
AVG_NUM=3

# -------------------------------------------------------
# >>> Setup data

# Stage 0: Separate train and val sets and format them as required
if [ ${STAGE} -le 0 ] && [ ${STOP_STAGE} -ge 0 ]; then
  source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

  echo "----- Separating train and val sets -----"
  python ${HOME}/adapting-llm-based-tts/src/adapting_tts/separate_train_val.py \
    --input_file ${SCRATCH}/data/openbible-haitian-creole/train.csv \
    --val_percent 0.1

  echo "----- Creating Kaldi style datasets for train & val sets -----"
  python ${HOME}/adapting-llm-based-tts/src/adapting_tts/cosyvoice_prepare_data.py \
    --input_file ${SCRATCH}/data/openbible-haitian-creole/train_train.csv \
    --output_dir ${TRAIN_DATA_DIR}
  python ${HOME}/adapting-llm-based-tts/src/adapting_tts/cosyvoice_prepare_data.py \
    --input_file ${SCRATCH}/data/openbible-haitian-creole/train_val.csv \
    --output_dir ${DEV_DATA_DIR}

  deactivate
fi

# -------------------------------------------------------
# >>> Training

source ${SCRATCH}/cosyvoice/CosyVoice/.venv/bin/activate

# Stage 1: Create speaker embeddings
if [ ${STAGE} -le 1 ] && [ ${STOP_STAGE} -ge 1 ]; then
  for x in $TRAIN_DATA_DIR $DEV_DATA_DIR; do 
    echo "Extract campplus speaker embedding from data in $x"
    ${SCRATCH}/cosyvoice/CosyVoice/tools/extract_embedding.py \
        --dir $x \
        --onnx_path ${PRETRAINED_MODEL_DIR}/campplus.onnx
    echo "Created files utt2embedding.pt, spk2embedding.pt in $x"
  done
fi

# Stage 2: Create speech tokens 
if [ ${STAGE} -le 2 ] && [ ${STOP_STAGE} -ge 2 ]; then
  for x in $TRAIN_DATA_DIR $DEV_DATA_DIR; do
    echo "Extract discrete speech token from data in $x"
    ${SCRATCH}/cosyvoice/CosyVoice/tools/extract_speech_token.py \
        --dir $x \
        --onnx_path ${PRETRAINED_MODEL_DIR}/speech_tokenizer_v3.onnx
    echo "Created file utt2speech_token.pt in $x"
  done
fi

# Stage 3: Shard audios into parquet files
if [ ${STAGE} -le 3 ] && [ ${STOP_STAGE} -ge 3 ]; then
  for x in $TRAIN_DATA_DIR $DEV_DATA_DIR; do
    echo "Prepare required parquet format data from data in $x"
    mkdir -p $x/parquet
    ${SCRATCH}/cosyvoice/CosyVoice/tools/make_parquet_list.py \
        --num_utts_per_parquet 1000 \
        --num_processes 8 \
        --src_dir $x \
        --des_dir $x/parquet
    echo "Created parquet files in $x/parquet"
  done
fi

# Stage 4: Train llm and flow model
if [ ${STAGE} -le 4 ] && [ ${STOP_STAGE} -ge 4 ]; then
  echo "----- Creating log & checkpoint folders on scratch & slurm disk -----"
  mkdir -p ${CHECKPOINT_DIR_SLURM} ${LOG_DIR_SLURM}
  if [ ! -d $CHECKPOINT_DIR ]; then
    mkdir -p ${CHECKPOINT_DIR}
  fi
  if [ ! -d $LOG_DIR ]; then
    mkdir -p ${LOG_DIR}
  fi

  cleanup() {
    echo "----- Copying files back to scratch -----"
    cp -a ${LOG_DIR_SLURM}/. ${LOG_DIR}
    cp -a ${CHECKPOINT_DIR_SLURM}/. ${CHECKPOINT_DIR}
  }
  trap cleanup EXIT SIGTERM

  if [ $TRAIN_ENGINE == 'deepspeed' ]; then
    echo "Notice deepspeed has its own optimizer config. Modify conf/ds_stage2.json if necessary"
  fi

  for model in llm flow; do
    echo "Run training for $model"

    torchrun --nnodes=1 --nproc_per_node=${NUM_GPUS} \
      --rdzv_id=${SLURM_JOB_ID} --rdzv_backend="c10d" --rdzv_endpoint="localhost:1234" \
      ${SCRATCH}/cosyvoice/CosyVoice/cosyvoice/bin/train.py \
      --train_engine torch_ddp \
      --config ${CONFIG} \
      --train_data ${TRAIN_DATA_DIR}/parquet/data.list \
      --cv_data ${DEV_DATA_DIR}/parquet/data.list \
      --qwen_pretrain_path ${PRETRAINED_MODEL_DIR}/CosyVoice-BlankEN \
      --onnx_path ${PRETRAINED_MODEL_DIR} \
      --model $model \
      --checkpoint ${PRETRAINED_MODEL_DIR}/$model.pt \
      --model_dir ${CHECKPOINT_DIR_SLURM}/$model \
      --tensorboard_dir ${LOG_DIR_SLURM}/$model \
      --ddp.dist_backend "nccl" \
      --num_workers 4 \
      --prefetch 100 \
      --pin_memory \
      --use_amp \
      --deepspeed_config ${DEEPSPEED_CONFIG} \
      --deepspeed.save_states model+optimizer
  done
  
  cleanup
fi

# Stage 5: Average best models to make final model
# Replaces llm and flow model in copy of pretrained model
if [ ${STAGE} -le 5 ] && [ ${STOP_STAGE} -ge 5 ]; then
  echo "----- Copying pretrained model to ${FINAL_MODEL_DIR} -----"
  cp -a ${PRETRAINED_MODEL_DIR} ${FINAL_MODEL_DIR}

  for model in llm flow; do
    decode_checkpoint=${FINAL_MODEL_DIR}/${model}.pt
    echo "Averaging $model checkpoints from ${CHECKPOINT_DIR_SLURM}/$model"
    python ${SCRATCH}/cosyvoice/CosyVoice/cosyvoice/bin/average_model.py \
      --dst_model $decode_checkpoint \
      --src_path ${CHECKPOINT_DIR_SLURM}/$model \
      --num ${AVG_NUM} \
      --val_best
    echo "Saved final $model to $decode_checkpoint"
  done
fi

deactivate

# -------------------------------------------------------

ELAPSED=$(( SECONDS - START_TIME ))
HOURS=$(( ELAPSED / 3600 ))
MINUTES=$(( (ELAPSED % 3600) / 60 ))
SECS=$(( ELAPSED % 60 ))
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECS}s"
