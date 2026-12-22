"""
Convert data from CSV to JSONL data files for Pocket-TTS training.

If multiple INPUT_FILE are given, concatenate all of them into one dataset.

Each input file should contain columns:
    [speaker_id], audio, text, duration, [language], alignments, [start]

Create file OUTPUT_FILE (must have .jsonl extension). Overwrite if file
already exists. It will contain properties:
    'path', 'transcript', 'start', 'duration', 'words'

Usage:
    python pocketTTS_prepare_data.py \
        --input_file /path/to/dataset_1.csv \
        --input_file /path/to/dataset_2.csv \
        --output_file /path/to/output/manifest.jsonl
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        action="append",
        help="Path to CSV file containing dataset metadata (repeat for multiple input files)"
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to JSONL file where the formatted dataset will be saved"
    )

    return parser.parse_args()


def pocketTTS_process_dataset(
    df: pd.DataFrame
) -> pd.DataFrame|None:
    """
    Rename and drop columns as needed. Add 'start' column if not present.
    """
    # Make sure required columns are there
    cols = ["audio", "text", "duration", "alignments"]
    invalid_cols = [c for c in cols if c not in df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in file: {invalid_cols}")
        return None

    # Rename columns
    df = df.rename(columns={
        "audio": "path",
        "text": "transcript",
        "alignments": "words"
    })

    # Add "start column" (should be all 0)
    if "start" not in df.columns:
        print("Column `start` not found, defaulting to 0")
        df["start"] = 0.0

    # Drop unneeded columns
    df = df[["path", "transcript", "start", "duration", "words"]]    
    
    return df


def save_to_file(
    dfs: list,
    output_filename: str
) -> None:
    """
    Concatenate formatted data and save to given output file.
    """
    # Concatenate dataframes
    if not dfs:
        print(f"No valid input files, skipping output write")
        return
    
    print(f"Concatenating {len(dfs)} formatted files")
    output_df = pd.concat(dfs, ignore_index=True)
    if output_df.empty:
        print("No formatted data found, skipping output write")
        return

    output_filepath = Path(output_filename)
    if not output_filepath.exists():
        print(f"Creating new output file {output_filename}")
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
    else:
        print(f"File {output_filename} exists, overwriting")
    
    print(f"Saving merged dataset with {len(output_df)} rows to {output_filename}")

    # Parse alignments from string into JSON
    output_df["words"] = output_df["words"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )

    output_df.to_json(output_filename, orient="records", lines=True)


def pocketTTS_merge_datasets(
    input_filenames: list,
    output_filename: str,
) -> None:
    """
    Combine and format CSV files at given paths.
    """
    outputs = []

    for file in input_filenames:
        if not Path(file).exists():
            print(f"Input file {file} does not exist")
            continue

        # Load metadata from file into dataframe
        try:
            df = pd.read_csv(file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
            print(f"Could not read input file {file}: {e}")
            continue
        print(f"Processing input file {file} with {len(df)} rows")

        # Get formatted dataframe
        processed_df = pocketTTS_process_dataset(df)
        if processed_df is None:
            continue
        outputs.append(processed_df)

    save_to_file(outputs, output_filename)


def main():
    args = parse_args()

    # Check output file extension
    output_filetype = Path(args.output_file).suffix
    if output_filetype != ".jsonl":
        raise ValueError(f"Invalid output file extension: {output_filetype}")

    pocketTTS_merge_datasets(args.input_file, args.output_file)


if __name__ == "__main__":
    main()
