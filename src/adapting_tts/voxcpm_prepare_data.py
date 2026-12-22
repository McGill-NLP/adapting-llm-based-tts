"""
Convert data from CSV to JSONL data files for VoxCPM training or 
to txt files for batch inference.

If multiple INPUT_FILE are given, concatenate all of them into one dataset
and add dataset_id property. 

If REF_FILE is given, there must be either one file or the same number 
of files as input files. If TASK is train, and REF_FILE and 
REF_PERCENT are provided, add ref_audio and ref_duration properties to 
REF_PERCENT of the data.

Each input file should contain columns:
    speaker_id, audio, text, language, duration

For training, create file OUTPUT_FILE (must have .jsonl extension). Overwrite 
if file already exists. It will contain properties:
    audio, text, duration, [ref_audio], [ref_duration], [dataset_id]

For testing, create file OUTPUT_FILE (must have .txt extension). Overwrite if
file already exists. It will contain the text of one sample per line. VoxCPM2
supports voice cloning but this script does not include assigning reference
audios for inference.

Usage:
    # Training data
    python voxcpm_prepare_data.py \
        --input_file /path/to/dataset_1.csv \
        --input_file /path/to/dataset_2.csv \
        --output_file /path/to/output/manifest.jsonl \
        --ref_file /path/to/reference_audios_1.csv \
        --ref_file /path/to/reference_audios_2.csv \
        --ref_percent 0.4 \
        
    # Testing data
    python voxcpm_prepare_data.py \
        --input_file /path/to/dataset_1.csv \
        --input_file /path/to/dataset_2.csv \
        --output_file /path/to/output/samples.txt \
        --task test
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
        "--ref_file",
        type=str,
        default=[],
        action="append",
        help="Path to CSV file containing reference audio metadata (either one for all datasets or one per dataset)"
    )

    parser.add_argument(
        "--ref_percent",
        type=float,
        default=0.4,
        help="Percentage of data to have reference audios added for training"
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to file where the formatted dataset will be saved"
    )
    
    parser.add_argument(
        "--task",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Which task (train or test/inference) to format data for"
    )

    return parser.parse_args()


def sample_rows(
    df: pd.DataFrame,
    ref_percent: float
) -> tuple:
    """
    Sample given percentage of rows and return two dataframes as tuple
    (sample, remaining rows).
    """
    sample = df.groupby("speaker_id").sample(frac=ref_percent, random_state=42)
    remaining = df.drop(sample.index)
    print(f"Sampled {len(sample)} rows out of {len(df)}")
    return sample, remaining


def add_ref_audio(
    df: pd.DataFrame, 
    ref_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Add reference audio information to rows in dataframe from provided 
    reference audio dataframe. Assumes reference audio dataframe has at least
    one row and has all required columns.
    """    
    ref_df = ref_df[["speaker_id", "audio", "duration"]]

    df = df.merge(ref_df, on="speaker_id", how="left", suffixes=("", "_ref"))
    df = df.rename(
        columns={
            "audio_ref": "ref_audio",
            "duration_ref": "ref_duration",
        }
    )

    failed = df["ref_audio"].isna().sum()
    succeeded = df["ref_audio"].notna().sum()
    print(f"Added reference audios to {succeeded} rows, {failed} failed")

    return df


def voxcpm_process_dataset_train(
    df: pd.DataFrame,
    ref_df: pd.DataFrame|None, 
    ref_percent: float
) -> pd.DataFrame|None:
    """
    Rename and drop columns as needed. Add reference audio to REF_PERCENT of 
    the samples if REF_FILENAME is given.
    """
    if df.empty:
        return None

    add_ref = ref_df is not None and ref_percent > 0

    # Make sure required columns are there
    if add_ref:
        cols = ["speaker_id", "audio", "text", "duration"]
    else:
        cols = ["audio", "text", "duration"]
    invalid_cols = [c for c in cols if c not in df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in file: {invalid_cols}")
        return None

    # Add reference audio if needed
    if add_ref:
        print("Sampling rows to add reference audio")
        sample, remaining = sample_rows(df, ref_percent)

        if sample.empty:
            print("No rows sampled")
            output_df = remaining
        else:
            sample = add_ref_audio(sample, ref_df)
            if remaining.empty:
                print("No row remaining after sample")
                output_df = sample
            else:
                output_df = pd.concat([sample, remaining]).sort_index()
    else:
        print(f"No ref audio file given or ref_percent is 0, not adding reference audio")
        output_df = df.copy()

    # Remove unnecessary columns
    output_df = output_df.filter(
        items=["audio", "text", "duration", "ref_audio", "ref_duration"]
    )
    return output_df


def save_to_file(
    outputs: list,
    output_filename: str,
    is_test: bool
) -> None:
    """
    Concatenate formatted data and save to given output file.
    """
    # Concatenate all output data
    if not outputs:
        print(f"No valid input files, skipping output write")
        return

    if not is_test:        
        print(f"Merging {len(outputs)} formatted datasets")
        output_df = pd.concat(outputs, ignore_index=True)
        if output_df.empty:
            print("No formatted data found, skipping output write")
            return

    output_filepath = Path(output_filename)
    if not output_filepath.exists():
        print(f"Creating new output file {output_filename}")
        output_filepath.parent.mkdir(parents=True, exist_ok=True)
    else:
        print(f"File {output_filename} exists, overwriting")

    if is_test:
        # Strip and newline to each sample and save to text file for inference
        final_outputs = [s.strip() + "\n" for s in outputs]
        print(f"Saving test dataset with {len(final_outputs)} rows to {output_filename}")
        with open(output_filename, "w", encoding="utf-8") as f:
            f.writelines(final_outputs)
        return
    else:
        # Remove keys that are null/NaN and save to JSONL for training
        records = output_df.to_dict(orient="records")
        print(f"Saving merged train dataset with {len(output_df)} rows to {output_filename}")
        with open(output_filename, "w", encoding="utf-8") as f:
            for row in records:
                clean_row = {k: v for k, v in row.items() if pd.notna(v)}
                f.write(json.dumps(clean_row, ensure_ascii=False) + "\n")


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
    cols = ["speaker_id", "audio", "duration"]
    invalid_cols = [c for c in cols if c not in ref_df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in ref audio file: {invalid_cols}")
        return None

    # Remove duplicate speakers in case
    ref_df = ref_df[["speaker_id", "audio", "duration"]].drop_duplicates(subset=["speaker_id"])

    return ref_df


def voxcpm_merge_datasets_train(
    input_filenames: list,
    output_filename: str,
    ref_filenames: list,
    ref_percent: float
) -> None:
    """
    Combine and format CSV files at given paths. Add dataset ID to each 
    dataset if there are multiple.
    """
    outputs = []

    add_ref = len(ref_filenames) > 0 and ref_percent > 0
    add_dataset_id = len(input_filenames) > 1

    # If there is only one reference audio file, load it
    shared_ref_df = None
    if add_ref and len(ref_filenames) == 1:
        print(f"One ref audio file provided, taking all reference audios from {ref_filenames[0]}")
        shared_ref_df = load_ref_file(Path(ref_filenames[0]))
    elif add_ref:
        print(f"Multiple ref audio files given")

    for i, file in enumerate(input_filenames):
        # Load current dataset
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

        # Load reference audio metadata if needed
        ref_df = None
        if add_ref:
            if len(ref_filenames) == 1:
                ref_df = shared_ref_df
            else:
                print(f"Taking reference audios from {ref_filenames[i]} for input file {file}")
                ref_df = load_ref_file(Path(ref_filenames[i]))

        # Get processed dataset
        processed_df = voxcpm_process_dataset_train(df, ref_df, ref_percent)
        if processed_df is None:
            continue
        # Add dataset id to each file if needed
        if add_dataset_id:
            processed_df["dataset_id"] = i
        outputs.append(processed_df)

    save_to_file(outputs, output_filename, is_test=False)


def voxcpm_merge_datasets_test(
    input_filenames: list,
    output_filename: str
) -> None:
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

        # Get text column
        if "text" not in df.columns:
            print(f"Column `text` not found in file {file}, skipping")
            continue
        text = df["text"].dropna().astype(str)

        # Convert to list of strings
        print(f"Got {len(text)} samples")
        text_str = text.to_list()
        outputs.extend(text_str)

    save_to_file(outputs, output_filename, is_test=True)


def main():
    args = parse_args()
    if len(args.ref_file) > 1 and len(args.ref_file) != len(args.input_file):
        raise ValueError(f"Number of reference CSV files must be 1 or {len(args.input_file)}")

    is_test = args.task == "test"

    output_filetype = Path(args.output_file).suffix
    if is_test:
        if output_filetype != ".txt":
            raise ValueError(f"Invalid output file extension: {output_filetype}")
        voxcpm_merge_datasets_test(args.input_file, args.output_file)
    else:
        if output_filetype != ".jsonl":
            raise ValueError(f"Invalid output file extension: {output_filetype}")
        if not (0.0 <= args.ref_percent <= 1.0):
            raise ValueError(f"Invalid REF_PERCENT (must be between 0.0 and 1.0): {args.ref_percent}")
        voxcpm_merge_datasets_train(
                args.input_file,
                args.output_file,
                args.ref_file,
                args.ref_percent
            )

if __name__ == "__main__":
    main()
