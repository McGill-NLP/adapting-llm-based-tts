"""
Update data and log/checkpoint fields in OmniVoice configuration files based
if needed (e.g. for use on SLURM disk).

If MANIFEST is given, replace train manifest_path in DATA_CONFIG. 
Same for DEV_MANIFEST. Either way, save new copy to DATA_CONFIG_TEMP. 
If DATA_CONFIG or DATA_CONFIG_TEMP are not given, does not modify nor save a
copy of the data configuration.

If CHECKPOINT_DIR is given, replace either init_from_checkpoint (if RESUME not
set, i.e. default) or resume_from_checkpoint (if RESUME is set) in CONFIG with
the provided model directory so it will either start a new training run or 
resume training, respectively. Either way, save new copy to CONFIG_TEMP. 
If CONFIG or CONFIG_TEMP are not given, does not modify nor save a copy of the 
configuration file.

Usage:
    python omnivoice_setup_finetune.py \
        --train_manifest /path/to/token/train/data.lst \
        --dev_manifest /path/to/token/dev/data.lst \
        --data_config /path/to/data-config.json \
        --data_config_temp /path/to/data-config-on-slurm.json \
        --config /path/to/config.json \
        --config_temp /path/to/config-on-slurm.json \
        --checkpoint_dir /path/to/checkpoint
"""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_manifest",
        type=str,
        help="Path to manifest (.lst file) for tokenized training data"
    )

    parser.add_argument(
        "--dev_manifest",
        type=str,
        help="Path to manifest (.lst file) for tokenized dev/validation data"
    )

    parser.add_argument(
        "--data_config",
        type=str,
        help="Path to template data config (.json file)"
    )

    parser.add_argument(
        "--data_config_temp",
        type=str,
        help="Path to save data config (.json file), e.g. on SLURM"
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to template config (.json file)"
    )

    parser.add_argument(
        "--config_temp",
        type=str,
        help="Path to save config (.json file), e.g. on SLURM"
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        help="Path to model checkpoint to start or resume training from"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Set to resume an existing run from the checkpoint rather than starting a new one"
    )

    return parser.parse_args()


def prepare_data_config(
    input_filename: str,
    output_filename: str,
    train_manifest: str|None, 
    dev_manifest: str|None
) -> None:
    """
    Save a copy of given data config file to given output path. If given,
    replace train and dev manifest paths. Overwrites existing file.
    """
    with open(input_filename, "r") as f:
            config = json.load(f)

    print(f"Read data config from {input_filename}")

    # Replace paths if needed
    if train_manifest:
        # Check if provided paths exist
        if not Path(train_manifest).exists():
            raise FileNotFoundError(f"Provided manifest {train_manifest} not found")
        print(f"Setting train manifest path to {train_manifest}")
        config["train"][0]["manifest_path"] = [train_manifest]
    else:
        print(f"Train manifest path not provided")

    if dev_manifest:
        # Check if provided paths exist
        if not Path(dev_manifest).exists():
            raise FileNotFoundError(f"Provided manifest {dev_manifest} not found")
        print(f"Setting dev manifest path to {dev_manifest}")
        config["dev"][0]["manifest_path"] = [dev_manifest]
    else:
        print(f"Dev manifest path not provided")

    # Make sure parent folder exists and save
    Path(output_filename).parent.mkdir(parents=True, exist_ok=True)

    if Path(output_filename).exists():
        print(f"Output file {output_filename} exists, overwriting")
    with open(output_filename, "w") as f:
        json.dump(config, f)

    print(f"Saved data config to {output_filename}")


def prepare_config(
    input_filename: str, 
    output_filename: str,
    checkpoint_dir: str|None, 
    is_resume: bool
) -> None:
    """
    Save copy of config file to given output path. Set init/resume from 
    CHECKPOINT_DIR depending on IS_RESUME.
    """
    with open(input_filename, "r") as f:
        config = json.load(f)

    print(f"Read training config from {input_filename}")

    # Replace paths if necessary
    if checkpoint_dir is not None:
        # Check if provided paths exist
        if not Path(checkpoint_dir).exists():
            raise FileNotFoundError(f"Provided checkpoint path {checkpoint_dir} not found!")
        if is_resume:
            config["resume_from_checkpoint"] = checkpoint_dir
            config["init_from_checkpoint"] = None
        else:
            config["resume_from_checkpoint"] = None
            config["init_from_checkpoint"] = checkpoint_dir

    # Make sure parent folder exists and save
    Path(output_filename).parent.mkdir(parents=True, exist_ok=True)

    if Path(output_filename).exists():
        print(f"Output file {output_filename} exists, overwriting")
    with open(output_filename, "w") as f:
        json.dump(config, f)

    print(f"Saved training config to {output_filename}")


def main():
    args = parse_args()

    if args.config and args.config_temp:
        print(f"Saving copy of config file")
        prepare_config(
            args.config, args.config_temp, args.checkpoint_dir, args.resume
        )
    else:
        print(f"CONFIG/CONFIG_TEMP not provided, skipping config file")

    if args.data_config and args.data_config_temp:
        print(f"Saving copy of data config file")
        prepare_data_config(
            args.data_config, args.data_config_temp, args.train_manifest, args.dev_manifest
        )
    else:
        print(f"DATA_CONFIG/DATA_CONFIG_TEMP not provided, skipping data config file")


if __name__ == "__main__":
    main()
