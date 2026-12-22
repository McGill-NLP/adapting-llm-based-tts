"""
Convert data from CSV to Kaldi style data files for CosyVoice 3 training.

Assign utterance IDs to every sample, or reassign if already existing to 
prevent any duplicates. If multiple INPUT_FILE are given, concatenate all 
of them into one dataset. Resample audio to 24kHz if RESAMPLE flag is set. 

Each input file should contain columns:
    speaker_id, audio, text, [language], [duration]

Create files wav.scp, text, utt2spk, and spk2utt in the folder OUTPUT_DIR. 
Overwrite if files already exist. Resampled audios are saved to subfolder 
named resampled inside OUTPUT_DIR.

If INSTRUCT is included with a non-empty string, an instruct file will be
created in OUTPUT_DIR with whatever instruction is passed with the flag. 
If INSTRUCT is included with an empty string, the instruct file will not be 
created. Otherwise, the instruct file will be created with the default 
instructions, which is "You are a helpful assistant.<|endofprompt|>".

Usage:
    python cosyvoice_prepare_data.py \
        --input_file /path/to/dataset1.csv \
        --input_file /path/to/dataset2.csv \
        --output_dir /path/to/output/dir
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torchaudio


TARGET_SR = 24000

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
        "--output_dir",
        type=str,
        required=True,
        help="Path to directory where formatted data will be saved"
    )

    parser.add_argument(
        "--resample",
        action="store_true",
        help="Set to resample audio to 24kHz"
    )
    
    parser.add_argument(
        "--instruct",
        type=str,
        default="You are a helpful assistant.<|endofprompt|>",
        help="CosyVoice3 instruction prefix, set to '' to skip the instruct file"
    )
    
    return parser.parse_args()


def save_to_file(
    metadata: dict,
    output_filepath: Path
) -> None:
    """
    Save given dictionary to given file if it is not empty. Assumes the
    parent folder of output file exists.
    """
    if not metadata:
        print(f"Nothing to save to {output_filepath}, skipping output write")
        return

    if output_filepath.exists():
        print(f"File {output_filepath} exists, overwriting")

    print(f"Saving {len(metadata)} rows to {output_filepath}")
    with open(str(output_filepath), 'w') as f:
        for k, v in metadata.items():
            f.write(f'{k} {v}\n')


def save_to_files(
    utt2wav: dict,
    utt2text: dict,
    utt2spk: dict,
    spk2utt: dict,
    output_dirpath: Path,
    instruct_str: str
) -> None:
    """
    Writes formatted data to Kaldi style files in given directory.
    Assumes output directory exists.
    """
    # Save regular metadata files
    save_to_file(utt2wav, output_dirpath / 'wav.scp')
    save_to_file(utt2text, output_dirpath / 'text')
    save_to_file(utt2spk, output_dirpath / 'utt2spk')
    spk2utt_str = {k: " ".join(v) for k, v in spk2utt.items()}
    save_to_file(spk2utt_str, output_dirpath / 'spk2utt')

    if instruct_str == '':
        print("No instruct text provided, skipping instruct file")
        return

    # Make instruct file (utterance id -> instruct text) and save
    instruct = {k: instruct_str for k in utt2text.keys()}
    save_to_file(instruct, output_dirpath / 'instruct')


def cosyvoice_process_dataset(
    df: pd.DataFrame,
    start_id: int,
    dataset_id: int,
    resampled_dirname: str
) -> tuple|None:
    """
    Add or replace IDs to start from start_id to make sure they're unique.
    Append dataset ID to speakers in case of duplicate speaker ID.
    Makes 4 dicts for given file and returns them as a tuple along with end_id:
    utterance id -> audio path
    utterance id -> text
    utterance id -> speaker id
    speaker id -> utterance ids
    Resamples audio files if RESAMPLED DIR is given.
    """
    # So that it doesn't modify the start id
    if df.empty:
        return None
    
    # Make sure required columns are there
    required_cols = ["speaker_id", "audio", "text"]
    invalid_cols = [c for c in required_cols if c not in df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) missing from file: {invalid_cols}")
        return None
    
    resample = resampled_dirname != ""

    # Make IDs for samples (overwrites existing)
    end_id = start_id + len(df)
    print(f"Assigning IDs {start_id} to {end_id - 1}")
    df["id"] = [f"sample_{i:05d}" for i in range(start_id, end_id)]

    # Update speaker IDs
    df["speaker_id"] = df["speaker_id"].astype(str) + f"_DS_{dataset_id}"

    utt2wav = {}
    utt2text = {}
    utt2spk = {}
    spk2utt = defaultdict(list)

    # Iterate through data
    resample_failed = 0
    resample_succeeded = 0
    for row in df.itertuples():
        # Get metadatas
        text = str(row.text).strip()
        spk = row.speaker_id
        utt = row.id
        wav = str(row.audio)

        # Try to save resampled audio (must be 24000 kHz)
        if resample:
            out_path = Path(resampled_dirname) / f"{utt}.wav"
            tmp_path = out_path.with_suffix(".tmp.wav")
            try:
                orig_audio, sr = torchaudio.load(wav)
                if sr != TARGET_SR:
                    orig_audio = torchaudio.functional.resample(orig_audio, sr, TARGET_SR)
                torchaudio.save(str(tmp_path), orig_audio, TARGET_SR, format="wav")
                tmp_path.replace(out_path)
                wav = str(out_path)
                resample_succeeded += 1
            except Exception as e:
                print(f"Failed to resample/save {wav} ({utt}): {e}")
                if tmp_path.exists():
                    tmp_path.unlink()
                resample_failed += 1
                continue

        # Add metadata to dicts
        utt2wav[utt] = wav
        utt2text[utt] = text
        utt2spk[utt] = spk
        spk2utt[spk].append(utt)

    if resample:
        print(f"{resample_succeeded} samples resampled successfully, {resample_failed} failed")

    return utt2wav, utt2text, utt2spk, spk2utt, end_id


def cosyvoice_merge_datasets(
    input_filenames: list,
    output_dirname: str,
    resample: bool,
    instruct_str: str
) -> None:
    """
    Combine and format CSV files at given paths. Resamples audio if needed.
    """
    # Make output folder if doesn't exist
    output_dirpath = Path(output_dirname)
    if not output_dirpath.exists():
        print(f"Making output directory {output_dirname}")
        output_dirpath.mkdir(parents=True)
    else:
        print(f"Output directory {output_dirname} exists")

    # Make folder for resampled audio if needed
    resampled_dirname = ""
    if resample:
        resampled_dirpath = output_dirpath / "resampled"
        if not resampled_dirpath.exists():
            print(f"Making audio output directory {resampled_dirpath}")
            resampled_dirpath.mkdir(parents=True)
        else:
            print(f"Audio output directory {resampled_dirpath} exists, overwriting audio files inside")
        resampled_dirname = str(resampled_dirpath)
    else:
        print("No resampling will be done")

    all_utt2wav = {}
    all_utt2text = {}
    all_utt2spk = {}
    all_spk2utt = defaultdict(list)

    cur_id = 0
    for file_id, file in enumerate(input_filenames):
        # Load current dataset
        if not Path(file).exists():
            print(f"Input file {file} does not exist")
            continue

        try:
            df = pd.read_csv(file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
            print(f"Could not read input file {file}: {e}")
            continue
        
        print(f"Processing {file} with {len(df)} rows")
        result = cosyvoice_process_dataset(df, cur_id, file_id, resampled_dirname)

        # Skip if formatting not successful, otherwise combine
        if result is None:
            continue
        utt2wav, utt2text, utt2spk, spk2utt, cur_id = result
        all_utt2wav.update(utt2wav)
        all_utt2text.update(utt2text)
        all_utt2spk.update(utt2spk)
        for spk, utts in spk2utt.items():
            all_spk2utt[spk].extend(utts)

    save_to_files(
        all_utt2wav, 
        all_utt2text, 
        all_utt2spk, 
        all_spk2utt, 
        output_dirpath, 
        instruct_str
    )


def main():
    args = parse_args()

    cosyvoice_merge_datasets(
        args.input_file,
        args.output_dir,
        args.resample,
        args.instruct,
    )


if __name__ == "__main__":
    main()
