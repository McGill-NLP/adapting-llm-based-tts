"""
Convert data from CSV to JSONL data files for OmniVoice training or 
batch inference.

Assign utterance IDs to every sample, or reassign if already existing to 
prevent any duplicates. If multiple INPUT_FILE are given, concatenate all of
them into one dataset.

If TASK is test, and REF_FILE file is provided, add properties ref_audio
and ref_text. Assumes that all samples from all input files have speakers that
are found in REF_FILE (since testing should be one dataset at a time).

Each input file should contain columns:
    speaker_id, audio, text, language, [duration]

Create file OUTPUT_FILE (must have .jsonl extension). Overwrite if file
already exists. It will contain properties:
    id, audio_path, text, language_id, [ref_audio], [ref_text]

Usage:
    # Training data
    python omnivoice_prepare_data.py \
        --input_file /path/to/dataset_1.csv \
        --input_file /path/to/dataset_2.csv \
        --output_file /path/to/output/manifest.jsonl
    
    # Testing data
    python omnivoice_prepare_data.py \
        --input_file /path/to/dataset_1.csv \
        --input_file /path/to/dataset_2.csv \
        --output_file /path/to/output/samples.jsonl \
        --ref_file /path/to/reference_audios_1.csv \
        --task test
"""

import argparse
from pathlib import Path

import pandas as pd


LANGUAGE_MAP = {
    "hat": "ha",
    "mar": "mr",
    "yor": "yo"
}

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
        help="Path to file where the formatted dataset will be saved"
    )

    parser.add_argument(
        "--ref_file",
        type=str,
        help="Path to CSV file containing reference audio metadata"
    )

    parser.add_argument(
        "--task",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Which task (train or test/inference) to format data for"
    )

    return parser.parse_args()


def add_ref_audio(
    df: pd.DataFrame, 
    ref_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Add reference audio information to rows in dataframe from provided 
    reference audio dataframe. Assumes reference audio dataframe has at least
    one row and has all required columns.
    """    
    ref_df = ref_df[["speaker_id", "audio", "text"]]

    df = df.merge(ref_df, on="speaker_id", how="left", suffixes=("", "_ref"))
    df = df.rename(
        columns={
            "audio_ref": "ref_audio",
            "text_ref": "ref_text",
        }
    )

    failed = df["ref_audio"].isna().sum()
    succeeded = df["ref_audio"].notna().sum()
    print(f"Added reference audios to {succeeded} rows, {failed} failed")

    return df


def omnivoice_process_dataset(
    df: pd.DataFrame,
    start_id: int,
    ref_df: pd.DataFrame|None
) -> tuple|None:
    """
    Rename and drop columns as needed. Remap language code if there is a 
    mapping for it. Add or replace IDs to start from start_id to make sure
    they're unique. Add reference audio information if ref_df is not None.
    """
    # So that it doesn't modify the start id
    if df.empty:
        return None

    add_ref = ref_df is not None

    # Make sure required columns are there
    if add_ref:
        cols = ["speaker_id", "audio", "text", "language"]
    else:
        cols = ["audio", "text", "language"]
    invalid_cols = [c for c in cols if c not in df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in file: {invalid_cols}")
        return None

    # Make IDs for samples (overwrites existing)
    end_id = start_id + len(df)
    print(f"Assigning IDs {start_id} to {end_id - 1}")
    df["id"] = [f"sample_{i:05d}" for i in range(start_id, end_id)]

    # Change language ID to omnivoice ID
    df["language_id"] = df["language"].apply(
        lambda x: LANGUAGE_MAP.get(x) if x in LANGUAGE_MAP.keys() else x
    )

    # Add reference audio if needed
    if add_ref:
        df = add_ref_audio(df, ref_df)

    cols_out = ["id", "audio", "text", "language_id", "ref_audio", "ref_text"]
    df = df.filter(items=cols_out)
    df = df.rename(columns={"audio": "audio_path"})
    
    return df, end_id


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
    output_df.to_json(output_filename, orient="records", lines=True)


def load_ref_file(
    ref_filepath: Path
) -> pd.DataFrame|None:
    """
    Read given ref audio CSV into dataframe and return it, or return None if
    not successful.
    """
    if not ref_filepath.exists():
        print(f"Ref audio file {ref_filepath} does not exist")
        return None
    
    try:
        ref_df = pd.read_csv(ref_filepath)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Could not read ref audio file {ref_filepath}: {e}")
        return None

    # Make sure reference audios exist
    print(f"Got {len(ref_df)} reference audios from given file {ref_filepath}")
    if ref_df.empty:
        return None

    # Make sure required columns are there
    cols = ["speaker_id", "audio", "text"]
    invalid_cols = [c for c in cols if c not in ref_df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in ref audio file: {invalid_cols}")
        return None

    # Remove duplicate speakers in case
    ref_df = ref_df[["speaker_id", "audio", "text"]].drop_duplicates(subset=["speaker_id"])

    return ref_df


def omnivoice_merge_datasets(
    input_filenames: list,
    output_filename: str,
    ref_filename: str|None,
    is_test: bool
) -> None:
    """
    Combine and format CSV files at given paths.
    """
    cur_id = 0
    outputs = []

    # Try and read reference audio metadata if for testing
    ref_df = None
    if is_test:
        if ref_filename:
            # If reference audio file given, try to read it into a dataframe
            print("Task set to `test` and ref audio file provided")
            ref_filepath = Path(ref_filename)
            ref_df = load_ref_file(ref_filepath)
        else:
            # If not given, ignore and do not add reference audios
            print("Task set to `test`, but no ref audio file provided")
    elif ref_filename:
        print("Task set to `train` and ref audio file provided, ignoring ref audio file")

    if ref_df is None:
        print("Not adding reference audio information")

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

        # Skip if not successful, otherwise get formatted dataframe
        result = omnivoice_process_dataset(df, cur_id, ref_df)
        if result is None:
            continue
        processed_df, cur_id = result
        outputs.append(processed_df)

    save_to_file(outputs, output_filename)


def main():
    args = parse_args()

    output_filetype = Path(args.output_file).suffix
    if output_filetype != ".jsonl":
        raise ValueError(f"Invalid output file extension: {output_filetype}")

    omnivoice_merge_datasets(args.input_file, args.output_file, 
                             args.ref_file, args.task == "test")


if __name__ == "__main__":
    main()
