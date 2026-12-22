"""
Update data and log/checkpoint fields in PocketTTS configuration files based
if needed (e.g. for use on SLURM disk). Replaces paths in data if needed.

If TRAIN_JSONL is given, replace train_jsonl in CONFIG. Save a copy 
of the data in TRAIN_JSONL to TRAIN_JSONL_TEMP if given. Same for VAL_JSONL
and VAL_JSONL_TEMP. For both, if OLD_DATA_DIR and NEW_DATA_DIR are given, 
replace all the paths in OLD_DATA_DIR with NEW_DATA_DIR when saving the copy. 
Assumes folder structure relative to OLD_DATA_DIR and NEW_DATA_DIR are the 
same.

If CHECKPOINT_DIR is given, replace run_dir in CONFIG. If TOKENIZER is 
given, replace flow_lm.lookup_table.tokenizer_path in CONFIG. If MODEL_CONFIG 
is given, replace model_config in CONFIG.

Either way, save new copy to CONFIG_TEMP. If CONFIG or CONFIG_TEMP is not
given, does not modify nor save a copy of the configuration file.

Usage:
    python pocketTTS_setup_finetune.py \
        --train_jsonl /path/to/original/train_data.jsonl \
        --train_jsonl_temp /path/on/slurm_tmpdir/train_data.jsonl \
        --val_jsonl /path/to/original/val_data.jsonl \
        --val_jsonl_temp /path/on/slurm_tmpdir/val_data.jsonl \
        --config /path/to/original/config.yaml \
        --config_temp /path/on/slurm_tmpdir/config.yaml \
        --old_data_dir ${SCRATCH}/data \
        --new_data_dir ${SLURM_TMPDIR}/data \
        --model_config /path/to/model/config.yaml \
        --tokenizer /path/to/tokenizer.model \
        --checkpoint_dir /path/on/slurm_tmpdir/runs/
"""

import argparse
import json
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_jsonl",
        type=str,
        help="Path to original JSONL file with training data"
    )

    parser.add_argument(
        "--train_jsonl_temp",
        type=str,
        help="Path to save JSONL file with training data, e.g. on SLURM"
    )

    parser.add_argument(
        "--val_jsonl",
        type=str,
        help="Path to JSONL file with dev/validation data"
    )

    parser.add_argument(
        "--val_jsonl_temp",
        type=str,
        help="Path to save JSONL file with dev/validation data, e.g. on SLURM"
    )

    parser.add_argument(
        "--old_data_dir",
        type=str,
        help="Path to directory where data in TRAIN_JSONL is saved"
    )

    parser.add_argument(
        "--new_data_dir",
        type=str,
        help="Path to directory where data in TRAIN_JSONL_TEMP will be saved"
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to template config (.yaml file)"
    )

    parser.add_argument(
        "--config_temp",
        type=str,
        help="Path to save config (.yaml file), e.g. on SLURM"
    )

    parser.add_argument(
        "--model_config",
        type=str,
        help="Path to model config (.yaml file) for the model to start training from"
    )

    parser.add_argument(
        "--tokenizer",
        type=str,
        help="Path to trained tokenizer model (.model)"
    )

    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        help="Path to directory where the training script will save checkpoints"
    )
    
    return parser.parse_args()


def remap_path(
    path: Path,
    old_root: Path,
    new_root: Path
) -> str:
    """
    Remap PATH from OLD_ROOT to NEW_ROOT only if it is found under old_dir.
    """
    if path.is_relative_to(old_root):
        return str(Path(new_root) / path.relative_to(old_root))
    raise ValueError(f"Path {path} not found under {old_root}")


def prepare_json(
    input_filename: str,
    output_filename: str,
    old_data_dirname: str|None,
    new_data_dirname: str|None
) -> None:
    """
    If new and old data directories given, replace data audio paths in `path`. 
    Assumes the data has the same relative path starting from NEW_DATA_DIR and 
    OLD_DATA_DIR. Saves copy of data to given output path.
    """
    with open(input_filename, "r") as f:
        lines = f.readlines()

    print(f"Read {len(lines)} lines of data from {input_filename}")

    # Replace paths if needed
    remapped_lines = []
    if old_data_dirname and new_data_dirname:
        # Check if provided paths exist
        old_root = Path(old_data_dirname)
        new_root = Path(new_data_dirname)
        if not old_root.exists():
            raise FileNotFoundError(f"Provided data path {old_data_dirname} not found!")
        if not new_root.exists():
            raise FileNotFoundError(f"Provided data path {new_data_dirname} not found!")

        print(f"Remapping paths")
        for line in lines:
            meta = json.loads(line)
            meta["path"] = remap_path(Path(meta["path"]), old_root, new_root)
            remapped_lines.append(json.dumps(meta) + "\n")

        print(f"Remapped {len(remapped_lines)} paths")    
        
    # Make sure parent folder exists and save
    Path(output_filename).parent.mkdir(parents=True, exist_ok=True)

    if Path(output_filename).exists():
        print(f"Output file {output_filename} exists, overwriting")
    with open(output_filename, "w") as f:
        if remapped_lines:
            f.writelines(remapped_lines)
            print(f"Saved modified manifest to {output_filename}")
        else:
            f.writelines(lines)
            print(f"Saved manifest to {output_filename}")


def prepare_yaml(
    input_filename: str,
    output_filename: str,
    fields: dict
) -> None:
    """
    FIELDS should map fields (or path of fields) to their new value. Replace 
    FIELDS in config as needed. Save copy of config to given output path.
    """
    with open(input_filename, "r") as f:
        config = yaml.safe_load(f)

        for k, v in fields.items():
            if v:
                # If one string, replace field directly
                if type(k) == str:
                    if not Path(v).exists():
                        raise FileNotFoundError(f"Provided value for {k} ({v}) not found")
                    config[k] = v
                    continue

                # If tuple with one item, replace field directly
                if len(k) == 1:
                    if not Path(v).exists():
                        raise FileNotFoundError(f"Provided value for {k[0]} ({v}) not found")
                    config[k[0]] = v
                    continue

                # Otherwise must be tuple with multiple strings
                *parents, leaf = k
                node = config
                for p in parents:
                    node = node[p]
                if leaf not in node:
                    raise KeyError(f"{k} not found in {input_filename}")
                if not Path(v).exists():
                    raise FileNotFoundError(f"Provided value for {k} ({v}) not found")
                node[leaf] = v

    # Make sure parent folder exists and save
    Path(output_filename).parent.mkdir(parents=True, exist_ok=True)

    if Path(output_filename).exists():
        print(f"Output file {output_filename} exists, overwriting")
    with open(output_filename, "w") as f:
        yaml.safe_dump(config, f)

    print(f"Saved training config to {output_filename}")


def main():
    args = parse_args()

    # Replace stuff in jsonl
    # Replace stuff in jsonl files
    if args.train_jsonl and args.train_jsonl_temp:
        print("Saving copy of train data manifest")
        prepare_json(
            args.train_jsonl,
            args.train_jsonl_temp,
            args.old_data_dir,
            args.new_data_dir
        )
    else:
        print(f"TRAIN_JSONL/TRAIN_JSONL_TEMP not provided, skipping manifest")

    if args.val_jsonl and args.val_jsonl_temp:
        print("Saving copy of val data manifest")
        prepare_json(
            args.val_jsonl,
            args.val_jsonl_temp,
            args.old_data_dir,
            args.new_data_dir
        )
    else:
        print(f"VAL_JSONL/VAL_JSONL_TEMP not provided, skipping manifest")

    # Replace stuff in config file
    # Use original or new jsonl files depending on whether they were updated
    if args.config and args.config_temp:
        train_manifest = args.train_jsonl_temp if args.train_jsonl_temp \
            else args.train_jsonl
        val_manifest = args.val_jsonl_temp if args.val_jsonl_temp \
            else args.val_jsonl
        print("Saving copy of config file")
        prepare_yaml(
            args.config,
            args.config_temp,
            {
                "model_config": args.model_config,
                "train_jsonl": train_manifest,
                "valid_jsonl": val_manifest,
                "run_dir": args.checkpoint_dir,
                ("model_overrides", "flow_lm.lookup_table.tokenizer_path"): args.tokenizer
            }
        )
    else:
        print(f"CONFIG/CONFIG_TEMP not provided, skipping config file")


if __name__ == "__main__":
    main()
