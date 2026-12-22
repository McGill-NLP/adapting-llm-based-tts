# Adapting LLM-Based TTS Models for Low-Resource Languages

[About](#about) ⚡︎ [Installation](#installation) ⚡︎ [Usage](#installation) ⚡︎ [Pipeline](#pipeline)

# About

COMP400 project where I investigate finetuning VoxCPM, OmniVoice, and CosyVoice (and partially PocketTTS). I used the Haitian Creole, Marathi, and Yoruba TTS data from [OpenBibleTTS](https://arxiv.org/abs/2606.09553), as well as limited accented-English data.

The `src` folder has all the scripts for data download, data preparation, finetuning, inference, and evaluation, which can be installed as a package called **adapting_tts**. The `results` folder contains evaluation results, and the `requirements`, `config`, and `jobs` folders contain the experiment setups.

If there are any bugs please open an issue and I will fix them!

# Installation

I ran the experiments on a SLURM cluster which has variables `$HOME` for the user directory, `$SCRATCH` for the scratch directory, and `$SLURM_TMPDIR` for the directory that each job has access to while it runs.

[Python 3.10](https://www.python.org/downloads/) and [uv](https://docs.astral.sh/uv/getting-started/installation/) are required.

Clone this repository into **$HOME/adapting-llm-based-tts/** and install the package and requirements:

```bash
git clone git@github.com:06j07m/adapting-llm-based-tts.git ${HOME}/
cd ${HOME}/adapting-llm-based-tts/
uv sync
```

If uv is not available, pip can be used:

```bash
git clone git@github.com:06j07m/adapting-llm-based-tts.git ${HOME}/
cd ${HOME}/adapting-llm-based-tts/
pip install -r requirements/requirements_tamia.txt
pip install -e .
```

# Usage

Once the package is installed, each script can be called from the command line if the environment is active.

* Data download and preprocessing
    - `download-data` - Download an OpenBibleTTS language subset
    - `download-aligned-data` - Download an aligned OpenBibleTTS subset (for Pocket TTS)
    - `process-accent-data` - Process downloaded .zip files containing accented-English datasets
    - `separate-train-val` - Split training data into train and validation sets
* Model-specific scripts
    - `voxcpm-prepare-data`, `voxcpm-setup-finetune`, `voxcpm-infer` - VoxCPM data formatting, finetuning configuration, and inference
    - `omnivoice-prepare-data`, `omnivoice-setup-finetune`, `omnivoice-infer` - OmniVoice data formatting, finetuning configuration, and inference
    - `cosyvoice-prepare-data`, `cosyvoice-infer` - CosyVoice data formatting and inference
    - `pockettts-prepare-data`, `pockettts-setup-finetune` - PocketTTS data formatting and finetuning configuration
* Evaluation and analysis
    - `evaluate` - Compute evaluation metrics (e.g., WER, UTMOSv2) on synthesized outputs
    - `analyze` - Summarize mean/std metrics across evaluation results
    - `sample-outputs` - Copy and rename sampled synthesized, ground-truth, and reference audio files

However, for my experiments, I used the absolute paths to the scripts to avoid potential environment conflicts. 

# Pipeline

## Download and preprocess data

Some datasets require a Hugging Face token to download, which I added to my .bashrc file.

Make the data directory at **$SCRATCH/data**:

```bash
mkdir $SCRATCH/data
```

Download the Hugging Face datasets:

```bash
download-data \
    --subset_name Yoruba \
    --subset_language yor \
    --output_dir ${SCRATCH}/data/openbible-yoruba

download-aligned-data \
    --subset_name Yoruba \
    --subset_language yor \
    --output_dir ${SCRATCH}/data/openbible-yoruba
```

Download the accented-English data .zip files from Google Drive and process them:

```bash
unzip -q "Agric_fatiu.zip" -x "__MACOSX/*" -d temp

process-accent-data \
    --speaker_id Fatiu \
    --input_dir "temp/Agric_fatiu" \
    --output_dir "${SCRATCH}/data/Agric_fatiu" \
    --test_percent 0.15
```

See the following jobs: [Download-Datasets](jobs/download_datasets.sh), [Download-Aligned-Datasets](jobs/download_aligned_datasets.sh), [Process-Accent-Data](jobs/process_accent_data.sh)

## Clone and setup models

Each model family has a separate folder in $SCRATCH, with subfolders for the model code (cloned from GitHub), model weights if applicable, formatted data, checkpoints and logs, and inference/evaluation results.

Some models require a Hugging Face token to download, which I added to my .bashrc file.

<details>
<summary><h3>VoxCPM</h3></summary>

Create the model folders:

```bash
mkdir -p $SCRATCH/voxcpm/{models,data,checkpoints,logs,inference}
```

Clone the [VoxCPM source code](https://github.com/OpenBMB/VoxCPM) into **$SCRATCH/voxcpm/VoxCPM** and install dependencies:

```bash
git clone git@github.com:OpenBMB/VoxCPM.git $SCRATCH/voxcpm/
cd $SCRATCH/voxcpm/VoxCPM
uv sync
```

The frozen requirements are in the [voxcpm-requirements.txt](requirements/voxcpm-requirements.txt) file.

Clone the [VoxCPM2 model](https://huggingface.co/openbmb/VoxCPM2) into **$SCRATCH/voxcpm/models/VoxCPM2**:

```bash
source ${HOME}/adapting-llm-based-tts/.venv/bin/activate
hf download openbmb/VoxCPM2 --local-dir $SCRATCH/voxcpm/models/VoxCPM2
```
</details>

<details>
<summary><h3>OmniVoice</h3></summary>

Create the model directories:

```bash
mkdir $SCRATCH/omnivoice/{data,exp,inference}
```

Clone the [OmniVoice source code](https://github.com/k2-fsa/OmniVoice/) into **$SCRATCH/omnivoice/OmniVoice** and install dependencies:

```bash
git clone git@github.com:k2-fsa/OmniVoice.git $SCRATCH/omnivoice/
cd $SCRATCH/omnivoice/OmniVoice
uv sync
```

The frozen requirements are in the [omnivoice-requirements.txt](requirements/omnivoice-requirements.txt) file.

The model does not need to be cloned, but it uses a tokenizer which does. Clone this [Higgs Audio v2 Tokenizer](https://huggingface.co/eustlb/higgs-audio-v2-tokenizer) to **$SCRATCH/higgs-audio-v2-tokenizer**:

```bash
source ${HOME}/adapting-llm-based-tts/.venv/bin/activate
hf download eustlb/higgs-audio-v2-tokenizer --local-dir $SCRATCH/higgs-audio-v2-tokenizer
```
</details>

<details>
<summary><h3>CosyVoice</h3></summary>

Create the model directories:

```bash
mkdir $SCRATCH/cosyvoice/{models,data,checkpoints,logs,inference}
```

Clone the [Fun-CosyVoice 3.0 source code](https://github.com/QwenAudio/CosyVoice/) into **$SCRATCH/cosyvoice/CosyVoice** and install dependencies:

```bash
git clone --recursive git@github.com:QwenAudio/CosyVoice.git $SCRATCH/cosyvoice/
cd $SCRATCH/cosyvoice/CosyVoice
git submodule update --init --recursive
uv add -r requirements.txt
```

The frozen requirements are in the [cosyvoice-requirements.txt](requirements/cosyvoice-requirements.txt) file. The CosyVoice source code includes another repo, [Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS/tree/dd9105b34bf2be2230f4aa1e4769fb586a3c824e). Make sure that it's been installed properly in $SCRATCH/cosyvoice/CosyVoice/third_party/Matcha-TTS.

Clone the [Fun-CosyVoice-3-0.5B-2512 model](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) into **$SCRATCH/cosyvoice/models/CosyVoice3**:

```bash
source ${HOME}/adapting-llm-based-tts/.venv/bin/activate
hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --local-dir $SCRATCH/cosyvoice/models/CosyVoice3
```

You can also download the CosyVoice-ttsfrd package for better text tokenization (instructions in CosyVoice repo), but it's not required and I didn't do this for my experiments.
</details>

<details>
<summary><h3>PocketTTS</h3></summary>

Create the model directories:

```bash
mkdir $SCRATCH/pocketTTS/{data,tokenizers,runs,inference}
```

Clone the [Pocket TTS source code](https://github.com/kyutai-labs/pocket-tts/tree/main) into **$SCRATCH/pocketTTS/pocket-tts** and install dependencies:

```bash
git clone git@github.com:kyutai-labs/pocket-tts.git $SCRATCH/pocketTTS/
cd $SCRATCH/pocketTTS/pocket-tts
uv sync
```

The frozen requirements are in the [pocketTTS-requirements.txt](requirements/pocketTTS-requirements.txt) file.
</details>

## Run training

Create a template configuration file for each experiment. These should set the number of steps, learning rate, logging interval, and all other parameters that you want to modify except for the pretrained model, data and checkpoint paths. See the config/ folder for examples.

Separate the downloaded data into train-validation splits if needed:

```bash
separate-train-val \
    --input_file ${SCRATCH}/data/openbible-yoruba/train.csv \
    --val_percent 0.1
```

Format the downloaded data into model-specific training datasets and save them to **$SCRATCH/\<model\>/data**:

```bash
voxcpm-prepare-data \
    --input_file ${SCRATCH}/data/openbible-yoruba/train.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --ref_percent 0.4 \
    --output_file ${SCRATCH}/voxcpm/data/train_yor.jsonl

omnivoice-prepare-data \
    --input_file ${SCRATCH}/data/openbible-yoruba/train.csv \
    --output_file ${SCRATCH}/omnivoice/data/train_yor.jsonl

cosyvoice-prepare-data \
    --input_file ${SCRATCH}/data/openbible-yoruba/train_train.csv \
    --output_dir ${SCRATCH}/cosyvoice/data/train-yor
```

Move the data to `$SLURM_TMPDIR` and resolve the temporary paths in the formatted data files as well as the configuration files:

```bash
voxcpm-setup-finetune \
    --train_jsonl ${SCRATCH}/voxcpm/data/train_yor.jsonl \
    --train_jsonl_temp ${SLURM_TMPDIR}/train_yor.jsonl \
    --config ${HOME}/adapting-llm-based-tts/config/voxcpm-lora.yaml \
    --config_temp ${SLURM_TMPDIR}/config.yaml \
    --old_data_dir ${SCRATCH} \
    --new_data_dir ${SLURM_TMPDIR} \
    --model_dir ${SCRATCH}/voxcpm/models/VoxCPM2 \
    --log_dir ${SLURM_TMPDIR}/voxcpm/logs/ft-yor \
    --checkpoint_dir ${SLURM_TMPDIR}/voxcpm/checkpoints/ft-yor

omnivoice-setup-finetune \
    --train_manifest ${SLURM_TMPDIR}/tokens/train/data.lst \
    --data_config ${HOME}/adapting-llm-based-tts/config/omnivoice-data.json \
    --data_config_temp ${SLURM_TMPDIR}/data_config.json \
    --config ${HOME}/adapting-llm-based-tts/config/omnivoice-lora.json \
    --config_temp ${SLURM_TMPDIR}/config.json
```

I used the provided training scripts for each model to run the actual tokenization, training, and model averaging stages.

See the following jobs: any job with the model name followed by "ft" or "lora" in the name, for example [Omnivoice-Ft-Yoruba](jobs/omnivoice_ft_yor.sh), [Omnivoice-Lora-Accent](jobs/omnivoice_lora_accent.sh)

## Run inference

Generate synthesized audios using the downloaded test data and whichever model is being tested, and save the outputs to a folder in **$SCRATCH/\<model\>/inference**:

```bash
voxcpm-infer \
    --output_dir ${SCRATCH}/voxcpm/inference/ft-yoruba \
    --input_file ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --lora_dir ${SCRATCH}/voxcpm/checkpoints/ft-yor/latest/

omnivoice-infer \
    --output_dir ${SCRATCH}/omnivoice/inference/ft-yoruba \
    --input_file ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --model_dir ${SCRATCH}/omnivoice/exp/ft-yor/checkpoint-9500

cosyvoice-infer \
    --matcha_tts_path ${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS \
    --output_dir ${SCRATCH}/cosyvoice/inference/ft-yoruba \
    --input_file ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --model_dir ${SCRATCH}/cosyvoice/models/ft-yor
```

Sample a few outputs to listen to:

```bash
sample-outputs \
    --metadata ${SCRATCH}/data/openbible-yoruba/test.csv \
    --ref_file ${SCRATCH}/data/openbible-yoruba/reference_audios.csv \
    --input_file ${SCRATCH}/voxcpm/inference/ft-yoruba/inference.csv \
    --output_dir ${HOME}/samples/ \
    --prefix yoruba \
    --indices 10 20
```

See the following jobs: any job with the model name followed by "infer" in the title, such as [Omnivoice-Infer-Pretrained](jobs/omnivoice_infer_pretrained.sh), [Omnivoice-Infer-Ft](jobs/omnivoice_infer_ft_1.sh), [Omnivoice-Infer-Accent](jobs/omnivoice_accent_infer.sh)

## Evaluate

Evaluation requires a different environment because the package dependencies conflict with the others. Create a separate directory at **$SCRATCH/eval-tts**:

```bash
mkdir $SCRATCH/eval-tts
cd $SCRATCH/eval-tts
uv add -r ${HOME}/adapting-llm-based-tts/requirements/eval-requirements.txt
```

Evaluate the files created by the inference step to compute metrics:

```bash
evaluate \
    --input_file ${SCRATCH}/voxcpm/inference/ft-yoruba/inference.csv \
    --output_file ${SCRATCH}/voxcpm/inference/ft-yoruba/evaluated.csv \
    --metrics "utmos" "wer" \
    --system_name "voxcpm" \
    --asr-lang "yor_Latn"
```

Summarize the metrics into a results CSV:

```bash
analyze \
    --input_file ${SCRATCH}/voxcpm/inference/ft-yoruba/evaluated.csv Yoruba \
    --output_file ${HOME}/results.csv \
    --columns "voxcpm_wer" "voxcpm_utmos"
```

See the following jobs: any job with the model name followed by "eval" in the title, such as [Omnivoice-Eval-Pretrained](jobs/omnivoice_eval_pretrained.sh), [Omnivoice-Eval-Ft](jobs/omnivoice_eval_ft_1.sh)