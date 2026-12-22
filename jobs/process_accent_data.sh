#!/bin/bash
#SBATCH --job-name=Process-Accent-Datasets
#SBATCH --partition=main-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-01:00:00

set -e

START_TIME=$(date +%s)
echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) starting on $(hostname) at $(date)"

# -------------------------------------------------------
# >>> Extract and process data

# Load environment
source ${HOME}/adapting-llm-based-tts/.venv/bin/activate

raw_folders=("Agric_fatiu" "Agric_precious" "Civic_fatiu 2" "Civic_precious")
output_folders=("Agric_fatiu" "Agric_precious" "Civic_fatiu" "Civic_precious")
speakers=("Fatiu" "Precious" "Fatiu" "Precious")

# Make temporary directory to work with
mkdir working

for i in {0..3}; do
    echo "----- Unzipping: ${raw_folders[${i}]} -----"
    # Unzip into temporary dir
    unzip -q "${raw_folders[${i}]}.zip" -x "__MACOSX/*" -d working

    # Process and save to scratch
    echo "----- Working on: ${raw_folders[${i}]} -----"
    python ${HOME}/adapting-llm-based-tts/src/adapting_tts/process_accent_data.py \
        --speaker_id ${speakers[${i}]} \
        --input_dir "working/${raw_folders[${i}]}" \
        --output_dir "${SCRATCH}/data/${output_folders[${i}]}" \
        --test_percent 0.15
    
    # Clear temporary dir
    rm -rf working/*
done

# Remove temporary dir
rmdir working

deactivate

# -------------------------------------------------------

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))
SECONDS=$((DURATION % 60))

echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) finished on $(hostname) at $(date)"
echo "Total duration: ${HOURS}h ${MINUTES}m ${SECONDS}s"
