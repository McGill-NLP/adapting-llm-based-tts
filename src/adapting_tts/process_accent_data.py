"""
Combine accent audio and metadata files into one folder per dataset.

INPUT_DIR is an unzipped folder that contains subfolders with .wav files and 
a .tsv file in each. Iterate through each subfolder and copy the audio files
to audio folder inside OUTPUT_DIR.

Designate TEST_PERCENT (default 0.15) of audio files as test set. Save 
combined metadata from all subfolders to train.csv, test.csv, 
reference_audios.csv in OUTPUT_DIR. Assumes that INPUT_FOLDER contains
audio from a single speaker, identified by SPEAKER_ID.

The original metadata should have columns: 
    audio-path, recording-id, text-id, [blank], text
The new metadata has columns:
    speaker_id, audio, text, id

Usage:
    python process_accent_data.py \
        --speaker_id speakerName \
        --input_dir /path/to/input/dir \
        --output_dir /path/to/save/dir \
        --test_percent 0.15
"""

import argparse
import shutil
from pathlib import Path
from os import scandir

import pandas as pd

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--speaker_id",
        type=str,
        required=True,
        help="Speaker name or ID to use in the speaker_id column"
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory to read data from, should contain subfolders with .wav and .tsv files"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the processed dataset to"
    )

    parser.add_argument(
        "--test_percent",
        type=float,
        default=0.15,
        help="Percent of samples to use as validation/test set"
    )

    return parser.parse_args()


def get_subdirs(
    dirname: str
) -> list:
    """
    Get paths of subdirectories inside given directory.
    """
    subdirs = []
    with scandir(dirname) as it:
        for entry in it:
            if entry.is_dir():
                subdirs.append(entry.path)

    return subdirs


def process_subdir(
    dirname: str,
    output_audio_dirname: Path|str,
    speaker_id: str
) -> pd.DataFrame|None:
    """
    Process data in give subfolder. Copy audios to output audio 
    folder and updata metadata for all audios.
    """
    # Read metadata
    folder_metadata = Path(dirname, "recorder.tsv")

    if not folder_metadata.exists():
        print(f"Metadata file {folder_metadata} not found, skipping subfolder")
        return None

    try:
        folder_df = pd.read_csv(str(folder_metadata), sep="\t", header=None)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Failed to read {folder_metadata}: {e}")
        return None

    # Set column names to be more clear
    if folder_df.shape[1] != 5:
        print(f"Unexpected column count ({folder_df.shape[1]}) in {folder_metadata}, skipping subfolder")
        return None

    folder_df.columns = ["audio", "recording", "text_set", "blank", "text"]

    # Go through audios
    all_audios = {}
    failed = 0
    succeeded = 0

    print(f"Copying audios")
    for i, row in enumerate(folder_df.itertuples()):
        # Path to copy from and to
        file_path = Path(str(row.audio))
        old_path = Path(dirname, file_path.name)
        new_path = Path(output_audio_dirname, file_path.name)
              
        # Info to add to metadata
        audio_meta = str(new_path)
        text_meta = str(row.text).strip()
        speaker_meta = speaker_id
        id_meta = f"{file_path.stem}"

        # Make sure audio exists
        if not old_path.exists():
            print(f"File {str(file_path)} not found at {str(old_path)}, skipping")
            failed += 1
            continue

        # Copy to new file and save new metadata
        try:
            shutil.copy(str(old_path), str(new_path))

            all_audios[i] = {
                "speaker_id": speaker_meta,
                "audio": audio_meta,
                "text": text_meta,
                "id": id_meta
            }
        except Exception as e:
            print(f"File {str(old_path)} failed to copy: {e}")
            failed += 1
            continue

        # Progess message
        if i % 50 == 0:
            print(f"...{i} done")
        
        succeeded += 1

    print(f"{succeeded} samples processed successfully, {failed} failed")

    # Convert metadata into dataframe
    return pd.DataFrame.from_dict(all_audios, orient="index")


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


def save_all_metadata(
    dfs: list,
    output_dirpath: Path,
    test_percent: float
) -> None:
    """
    Save metadata dicts to CSV files. Overwrites existing data.
    """
    if len(dfs) == 0:
        print("No valid metadata across any subfolders, skipping output write")
        return

    # Concatenate all metadata dataframes
    print(f"Concatenating {len(dfs)} metadata files")
    new_df = pd.concat(dfs, ignore_index=True)
    if new_df.empty:
        print("All subfolders had 0 valid audio files, skipping output write")
        return

    # Make reference csv (first row)
    ref_filepath = output_dirpath / "reference_audios.csv"
    print(f"Saving reference audio metadata to {ref_filepath}")
    save_metadata(new_df.iloc[[0]], ref_filepath)

    # Make train and test metadata CSVs
    split_at = round(len(new_df) * test_percent)
    
    train_df = new_df.iloc[split_at:, :]
    train_filepath = output_dirpath / "train.csv"
    print(f"Saving train split with {len(train_df)} rows to {train_filepath}")
    save_metadata(train_df, train_filepath)

    test_df = new_df.iloc[:split_at, :]
    test_filepath = output_dirpath / "test.csv"
    print(f"Saving test split with {len(test_df)} rows to {test_filepath}")
    save_metadata(test_df, test_filepath)


def process_dir(
    input_dirname: str,
    output_dirname: str,
    speaker_id: str,
    test_percent: float
) -> None:
    """
    Process all subfolders in given directory.
    """
    # Get list of input subfolders
    subdirs = get_subdirs(input_dirname)
    if not subdirs:
        print(f"No subdirectories found in {input_dirname}")
        return
    print(f"Found {len(subdirs)} subdirectories in {input_dirname}")
    
    # Make folder for dataset
    output_dirpath = Path(output_dirname)
    if not output_dirpath.exists():
        print(f"Creating output folder {output_dirpath}")
        output_dirpath.mkdir(parents=True)
    else:
        print(f"Output folder already exists")

    audio_dirpath = output_dirpath / "audio"
    if not audio_dirpath.exists():
        print(f"Creating folder {audio_dirpath} for all audios")
        audio_dirpath.mkdir()
    else:
        print(f"Folder for audio files already exists")

    # Go through each subfolder and process audio and metadata
    metadata_dfs = []
    for sd in subdirs:
        print(f"Processing content of {sd}")
        metadata = process_subdir(sd, audio_dirpath, speaker_id)
        if metadata is not None:
            metadata_dfs.append(metadata)

    save_all_metadata(metadata_dfs, output_dirpath, test_percent)


def main():
    args = parse_args()

    process_dir(args.input_dir, args.output_dir, args.speaker_id, args.test_percent)


if __name__ == "__main__":
    main()
