#!/usr/bin/env bash
#SBATCH --job-name=Cosyvoice-Infer-Pretrained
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
module load cuda/11.8

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "NVIDIA SMI:"
nvidia-smi

# -------------------------------------------------------
# >>> Setup environment variables

export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS:${SCRATCH}/cosyvoice/CosyVoice:${PYTHONPATH:-}

# -------------------------------------------------------
# >>> Inference

source ${SCRATCH}/cosyvoice/CosyVoice/.venv/bin/activate

echo "----- Synthesizing Yoruba audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/cosyvoice_infer.py \
	--matcha_tts_path ${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS \
	--output_dir ${SCRATCH}/cosyvoice/inference/pretrained-yoruba \
	--input_file ${SCRATCH}/data/openbible-yoruba/test.csv \
	--ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
	--model_dir ${SCRATCH}/cosyvoice/models/CosyVoice3/

echo "----- Synthesizing Haitian Creole audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/cosyvoice_infer.py \
	--matcha_tts_path ${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS \
	--output_dir ${SCRATCH}/cosyvoice/inference/pretrained-haitian-creole \
	--input_file ${SCRATCH}/data/openbible-haitian-creole/test.csv \
	--ref_file ${SCRATCH}/data/openbible-haitian-creole/reference_audios.csv \
	--model_dir ${SCRATCH}/cosyvoice/models/CosyVoice3/

echo "----- Synthesizing Marathi audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/cosyvoice_infer.py \
	--matcha_tts_path ${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS \
	--output_dir ${SCRATCH}/cosyvoice/inference/pretrained-marathi \
	--input_file ${SCRATCH}/data/openbible-marathi/test.csv \
	--ref_file ${SCRATCH}/data/openbible-marathi/reference_audios.csv \
    --model_dir ${SCRATCH}/cosyvoice/models/CosyVoice3/

deactivate

# -------------------------------------------------------
# >>> Sample audios

source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

echo "----- Sampling Haitian Creole audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-haitian-creole/test.csv \
    --ref_file ${SCRATCH}/data/openbible-haitian-creole/reference_audios.csv \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-haitian-creole/inference.csv \
    --output_dir ${HOME}/cosyvoice_zeroShot/ \
    --prefix haitianCreole \
    --indices 10 20

echo "----- Sampling Marathi audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-marathi/test.csv \
    --ref_file ${SCRATCH}/data/openbible-marathi/reference_audios.csv \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-marathi/inference.csv \
    --output_dir ${HOME}/cosyvoice_zeroShot/ \
    --prefix marathi \
    --indices 10 20

echo "----- Sampling Yoruba audio: Pretrained -----"
python ${HOME}/adapting-llm-based-tts/src/adapting_tts/sample_outputs.py \
    --metadata ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --input_file ${SCRATCH}/cosyvoice/inference/pretrained-yoruba/inference.csv \
    --output_dir ${HOME}/cosyvoice_zeroShot/ \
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

