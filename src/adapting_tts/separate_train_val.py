"""
Separate given data into train and validation splits.

Take INPUT_FILE, a csv with one row per data sample, and samples 
VAL_PERCENT of it to be a validation (or test) set. Sampling is random.

Saves the validation samples into VAL_OUTPUT_FILE, and the remaining 
(1-VAL_PERCENT) into TRAIN_OUTPUT_FILE.

If VAL_OUTPUT_FILE and/or TRAIN_OUTPUT_FILE are not provided, they will
default to the same file path as INPUT_FILE but with suffixes _train and _val.

Usage:
    python separate_train_val.py \
        --input_file /scratch/data/train.csv \
        --train_output_file /scratch/newdata/train.csv \
        --val_output_file /scratch/newdata/val.csv \
        --val_percent 0.2
"""

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to CSV with all samples"
    )

    parser.add_argument(
        "--train_output_file",
        type=str,
        help="Path to CSV to save train split"
    )

    parser.add_argument(
        "--val_output_file",
        type=str,
        help="Path to CSV to save val (or test) split"
    )

    parser.add_argument(
        "--val_percent",
        type=float,
        default=0.2,
        help="Percent of training samples to use as val split"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible splits"
    )

    return parser.parse_args()


def save_metadata(
    df: pd.DataFrame,
    output_filepath: Path
) -> None:
    if not output_filepath.exists():
        print(f"Creating new output file {output_filepath}")
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
    else:
        print(f"File {output_filepath} exists, overwriting")

    df.to_csv(str(output_filepath), index=False)


def split_data(
    input_filename: str,
    train_output_filename: str|None,
    val_output_filename: str|None,
    val_percent: float,
    seed: int|None
) -> None:
    """
    Split CSV into 2 CSVs and save.
    """
    # Read original csv
    input_filepath = Path(input_filename)
    if not input_filepath.exists():
        print(f"File {input_filename} does not exist")
        return

    try:
        input_df = pd.read_csv(input_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Failed to read {input_filename}: {e}")
        return None

    if input_df.empty:
        print(f"File {input_filename} is empty, skipping split")
        return
    
    # Get val samples
    val_df = input_df.sample(frac=val_percent, random_state=seed)
    train_df = input_df.drop(val_df.index)

    # Save to new files depending on if filenames were provided
    train_filepath = (
        Path(train_output_filename)
        if train_output_filename
        else input_filepath.parent / f"{input_filepath.stem}_train.csv"
    )
    print(f"Saving train split with {len(train_df)} rows to {train_filepath}")
    save_metadata(train_df, train_filepath)

    val_filepath = (
        Path(val_output_filename)
        if val_output_filename
        else input_filepath.parent / f"{input_filepath.stem}_val.csv"
    )
    print(f"Saving val/test split with {len(val_df)} rows to {val_filepath}")
    save_metadata(val_df, val_filepath)


def main():
    args = parse_args()

    split_data(
        args.input_file,
        args.train_output_file,
        args.val_output_file,
        args.val_percent,
        args.seed,
    )


if __name__ == "__main__":
    main()
