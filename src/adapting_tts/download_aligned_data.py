"""
Download OpenBibleTTS language subset with alignments.

Download dataset from HuggingFace and save audio to subfolders train_audio, 
test_audio in OUTPUT_DIR. Save metadata to train_aligned.csv, 
test_aligned.csv, reference_audios_aligned.csv in OUTPUT_DIR.

If OUTPUT_DIR exists, only save the audio files which are not already
present. If metadata files exist, overwrites them.

Metadata contains columns:
    speaker_id, audio, text, language, duration, alignments

Set STREAMING flag to download in streaming mode (defaults to false).

Usage:
    python download_aligned_data.py \
        --subset_name Yoruba \
        --subset_language yor \
        --output_dir /path/to/save/dir
"""

import argparse
from pathlib import Path

from datasets import load_dataset, Dataset, IterableDataset, DatasetDict, IterableDatasetDict
import pandas as pd
import torch
import torchaudio

DATASET_NAME = "davidguzmanr/open-bible-resources-timestamps"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subset_name",
        type=str,
        required=True,
        help="Name of subset e.g. Apali"
    )

    parser.add_argument(
        "--subset_language",
        type=str,
        required=True,
        help="Language code of the language in the subset e.g. ena"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save the dataset e.g. /data/open-bible-resources-apali"
    )

    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Set to stream dataset, otherwise defaults to no streaming"
    )
    return parser.parse_args()


def download_from_hf(
    dataset_name: str,
    subset_name: str,
    streaming: bool
) -> IterableDatasetDict|DatasetDict:
    """
    Load dataset from HF.
    """
    print(f"Loading subset {subset_name} from {dataset_name}")
    print(f"Streaming: {streaming}")
    dataset = load_dataset(dataset_name, name=subset_name, streaming=streaming)

    return dataset


def save_subset(
    subset: IterableDatasetDict|DatasetDict,
    output_dirname: str,
    subset_language: str
) -> None:
    """
    Save dataset to given folder.
    """
    # Make folder for dataset
    output_dirpath = Path(output_dirname)

    if not output_dirpath.exists():
        print(f"Creating output folder {output_dirname}")
        output_dirpath.mkdir(parents=True)
    else:
        print(f"Output folder {output_dirname} already exists")

    # Save splits
    for split, split_data in subset.items():
        print(f"Saving {split} split to folder {output_dirname}")
        save_split(str(split), split_data, output_dirpath, subset_language)


def save_metadata(
    metadata: dict,
    filepath: Path
) -> None:
    """
    Save metadata dict to CSV file. Overwrites existing data in file.
    """
    if not metadata:
        print("No metadata, skipping output write")
        return

    if filepath.exists():
        print(f"File {filepath} exists, overwriting")

    meta_records = list(metadata.values())
    meta_df = pd.DataFrame.from_records(meta_records)
    meta_df.to_csv(str(filepath), index=False)


def save_split(
    split: str,
    split_dataset: Dataset|IterableDataset, 
    output_dirpath: Path, 
    subset_language: str
) -> None:
    """
    Save given split of a dataset in a subfolder of the given folder.
    """
    # Make folder for audio
    audio_dirpath = output_dirpath / f"{split}_audio"
    if not audio_dirpath.exists():
        print(f"Making folder {audio_dirpath} for {split} audio")
        audio_dirpath.mkdir(parents=True)
    else:
        print(f"Folder {audio_dirpath} already exists")

    # Make metadata file(s)
    meta_filepath = output_dirpath / f"{split}_aligned.csv"
    ref_filepath = output_dirpath / f"reference_audios_aligned.csv"

    ref_audios = {}
    all_audios = {}
    failed = 0
    succeeded = 0

    # Iterate through data and save to .wav
    print(f"Saving {split} audio files")
    for i, row in enumerate(split_dataset):
        audio_path = audio_dirpath / f"{i:05d}.wav"

        # Only save rows with good alignment
        alignment_ok = row["timestamps"]["status"] == "ok"
        if not alignment_ok:
            continue

        # Info to add to metadata
        path_meta = str(audio_path)
        text_meta = row["text"]
        language_meta = subset_language
        speaker_meta = row["speaker_id"]
        duration_meta = row["duration_seconds"]
        alignment_meta = row["timestamps"]["words"]

        row_meta = {
            "speaker_id": speaker_meta,
            "audio": path_meta,
            "text": text_meta,
            "language": language_meta,
            "duration": duration_meta,
            "alignments": alignment_meta
        }
    
        # Save audio file if needed
        if not audio_path.exists():
            tmp_path = audio_path.with_suffix(".tmp.wav")
            try:
                torchaudio.save(str(tmp_path), 
                                torch.Tensor(row["audio"]["array"]), 
                                row["audio"]["sampling_rate"],
                                format="wav")
                tmp_path.replace(audio_path)
            # Catch audio saving failures
            except Exception as e:
                print(f"Audio {i} could not be saved: {e}")
                failed += 1
                if tmp_path.exists():
                    tmp_path.unlink()
                continue

        # Save to metadata if needed
        if split == "train":
            if speaker_meta not in ref_audios:
                ref_audios[speaker_meta] = row_meta

        all_audios[i] = row_meta

        # Progess message
        if i % 50 == 0:
            print(f"...{i} done")
        
        succeeded += 1

    print(f"{succeeded} samples processed successfully, {failed} failed")

    # Make file for metadata
    print(f"Saving {split} metadata to {meta_filepath}")
    save_metadata(all_audios, meta_filepath)

    # Save reference audio metadata file
    if split == "train":
        print(f"Saving reference audio metadata to {ref_filepath}")
        save_metadata(ref_audios, ref_filepath)


def main():
    args = parse_args()

    dataset = download_from_hf(DATASET_NAME, args.subset_name, args.streaming)
    
    save_subset(dataset, args.output_dir, args.subset_language)


if __name__ == "__main__":
    main()