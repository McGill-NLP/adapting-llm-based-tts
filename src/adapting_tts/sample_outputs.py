"""
Copy and rename sample audios from results of inference and their ground truths, 
and reference audios if applicable.

Sample rows specified in INDICES (0-indexed) for each speaker, or N random rows 
for each speaker if INDICES doesn't contain any rows. If N is also not specified,
defaults to 3 rows for each speaker.

INPUT_FILE should be the result of running inference and contain columns:
    [speaker_id], audio, [text], inference
If it doesn't have speaker_id, METADATA must be provided which matches paths in 
audio column to IDs in speaker_id column. Otherwise, an error is raised.

REF_FILE should be the metadata file of reference audios corresponding to the
data in INPUT_FILE. It should contain columns:
    speaker_id, audio, [text]
If REF_FILE is not provided, the reference audios will not be copied.

Copy the synthesized and ground truth audios to OUTPUT_DIR with names
<prefix>_<speakerID>_synthesis_<index>.wav and
<prefix>_<speakerID>_ground_truth_<index>.wav

Copy the reference audios, if applicable, to OUTPUT_DIR with names
<prefix>_<speakerID>_reference_audio_<i>.wav

Usage:
    # Random sampling:
    python sample_outputs.py \
        --ref_file /scratch/data/reference_audios.csv \
        --input_file /scratch/model/inference/infer.csv \
        --output_dir /home/samples/ \
        --prefix nameOfRunOrLanguage \
        --num 3

    # Sampling specific indices:
    python sample_outputs.py \
        --ref_file /scratch/data/reference_audios.csv \
        --input_file /scratch/model/inference/infer.csv \
        --output_dir /home/samples/ \
        --prefix nameOfRunOrLanguage \
        --indices 1 23 45
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata",
        type=str,
        help="Path to CSV with metadata from original dataset, including columns `audio` and `speaker_id`"
    )

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to CSV (with synthesized audios) to sample from, including columns `audio` and `inference`"
    )

    parser.add_argument(
        "--ref_file",
        type=str,
        help="Path to CSV with reference audios, including columns `speaker_id` and `audio`"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to folder to save samples to"
    )

    parser.add_argument(
        "--prefix",
        type=str,
        required=True,
        help="String to identify which dataset/inference run the samples are from"
    )

    parser.add_argument(
        "--num", 
        type=int,
        default=3,
        help="Number of audio files to randomly sample per speaker (defaults to 3)"
    )

    parser.add_argument(
        "--indices",
        type=int,
        nargs="*",
        default=[],
        help="Indices (0-indexed) of audio files to sample per speaker (defaults to random)"
    )

    return parser.parse_args()


def load_refs(
    ref_filename: str
) -> dict:
    """
    Make mapping from speaker_id to audio (path) from given reference file.
    Return empty dictionary if unable to read file or no reference audios found.
    """
    # Check if file exists
    ref_filepath = Path(ref_filename)
    if not ref_filepath.exists():
        print(f"Reference file {ref_filename} does not exist")
        return {}

    try:
        ref_df = pd.read_csv(ref_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Failed to read {ref_filename}: {e}")
        return {}

    cols = ["audio", "speaker_id"]
    invalid_cols = [c for c in cols if c not in ref_df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in reference file: {invalid_cols}")
        return{}

    if ref_df.empty:
        print(f"File {ref_filename} is empty")
        return {}

    # Create dict
    ref_df = ref_df.dropna(subset=["speaker_id", "audio"]).drop_duplicates(subset=["speaker_id"])
    refs = dict(zip(ref_df["speaker_id"].astype(str), ref_df["audio"].astype(str)))
    print(f"Loaded {len(refs)} reference audios")
    return refs


def sample(
    infer_filename: str,
    meta_filename: str|None,
    ref_filename: str|None,
    n: int,
    indices: list,
) -> dict:
    """
    Chooses samples from INFER_FILE corresponding to INDICES, or chooses N 
    random samples if INDICES is empty. Uses TEST_FILE to recover speaker IDs if
    needed. Finds corresponding reference audio path from REF_FILE. Returns 
    mapping from each speaker to a dict of {
        "refs": list of ref files,
        "truths": list of ground truth files,
        "infs": list of synthesized files,
        "indices": list of original indices
    }
    """
    # Make sure inference CSV is valid
    infer_filepath = Path(infer_filename)
    if not infer_filepath.exists():
        print(f"Input file {infer_filename} does not exist")
        return {}

    try:
        infer_df = pd.read_csv(infer_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Failed to read {infer_filename}: {e}")
        return {}

    cols = ["audio", "inference"]
    invalid_cols = [c for c in cols if c not in infer_df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in file: {invalid_cols}")
        return {}

    valid_inf = infer_df["inference"].notna() & (infer_df["inference"].astype(str).str.strip() != "")
    infer_df = infer_df.loc[valid_inf].copy()
    print(f"Loaded {len(infer_df)} rows with inference audios from {infer_filename}")
    
    if infer_df.empty:
        print(f"Input file {infer_filename} is empty")
        return {}
    
    # Make sure test metadata is provided if inference CSV has no speaker IDs
    # for back compatibility
    if "speaker_id" not in infer_df:
        print(f"Input file {infer_filename} does not have a speaker_id column")
        if meta_filename is None:
            raise ValueError(f"Metadata file not provided")

        meta_filepath = Path(meta_filename)
        if not meta_filepath.exists():
            raise ValueError(f"Metadata file {meta_filename} does not exist")

        try:
            meta_df = pd.read_csv(meta_filename)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
            raise ValueError(f"Failed to read {meta_filename}: {e}")

        cols = ["audio", "speaker_id"]
        invalid_cols = [c for c in cols if c not in meta_df.columns]
        if len(invalid_cols) > 0:
            raise ValueError(f"Required column(s) are not in metadata file: {invalid_cols}")

        if meta_df.empty:
            raise ValueError(f"File {meta_filename} is empty")

        # Assign speaker IDs to inference CSV using metadata CSV
        spk_lookup = meta_df[["audio", "speaker_id"]].drop_duplicates(subset=["audio"])
        infer_df = infer_df.merge(spk_lookup, on="audio", how="left")
        print(f"Created column speaker_id using metadata in {meta_filename}")

        # Make sure all of them have it
        missing_spk = infer_df["speaker_id"].isna().sum()
        if missing_spk > 0:
            print(f"{missing_spk} rows had no matching speaker_id in metadata file, skipping")
            infer_df = infer_df.dropna(subset=["speaker_id"])
    
    # Make dictionary mapping speaker ids to reference audio info
    refs = load_refs(ref_filename) if ref_filename else {}
    infer_df["speaker_id"] = infer_df["speaker_id"].astype(str)

    # Get samples from each speaker
    if len(indices) > 0:
        # If list of indices is provided, takes precedence over n
        infer_df["group_idx"] = infer_df.groupby("speaker_id").cumcount()
        sample = infer_df.loc[infer_df["group_idx"].isin(indices)]
    else:
        # If no list of indices, get m random samples where m = min(N, size of
        # smallest group)
        m = min(n, infer_df["speaker_id"].value_counts().min())
        sample = infer_df.sample(frac=1).groupby("speaker_id", sort=False).head(m)

    samples = {}
    # Get ground truth, synthesized, and row index for each sample and ref
    # audio for each speaker if available
    for row in sample.itertuples():
        spk = row.speaker_id
        if spk not in samples:
            samples[spk] = {
                "refs": [],
                "truths": [row.audio],
                "infs": [row.inference],
                "indices": [row.Index],
            }
        else:
            samples[spk]["truths"].append(row.audio)
            samples[spk]["infs"].append(row.inference)
            samples[spk]["indices"].append(row.Index)

        # Add reference audio if found in inference df or in dict that we made
        # for back compatibility
        if "ref_audio" in infer_df.columns:
            ref = row.ref_audio
        elif spk in refs:
            ref = refs[spk]
        else:
            ref = None

        if ref and pd.notna(ref) and ref not in samples[spk]["refs"]:
            samples[spk]["refs"].append(ref)
    
    print(f"Got {len(sample)} samples")
    return samples


def rename(
    samples: dict, 
    output_dirname: str, 
    prefix: str
) -> None:
    """
    Copies synthesized, ground truth, and reference audios (if applicable)
    into output folder and renames them with prefix, speaker, and index.
    """
    output_dirpath = Path(output_dirname)
    output_dirpath.mkdir(parents=True, exist_ok=True)

    succeeded = 0
    failed = 0
    if samples:
        for spk, spk_samples in samples.items():
            # Copy ground truth and inference files
            truths = spk_samples["truths"]
            refs = spk_samples["refs"]
            infs = spk_samples["infs"]
            indices = spk_samples["indices"]

            for i in range(len(truths)):
                idx = indices[i]
                try:
                    shutil.copy(truths[i], str(output_dirpath / f"{prefix}_{spk}_ground_truth_{idx}.wav"))
                    succeeded += 1
                except (shutil.SameFileError, PermissionError, OSError) as e:
                    print(f"Error occurred while copying {truths[i]}: {e}")
                    failed += 1

                try:
                    shutil.copy(infs[i], str(output_dirpath / f"{prefix}_{spk}_synthesis_{idx}.wav"))
                    succeeded += 1
                except (shutil.SameFileError, PermissionError, OSError) as e:
                    print(f"Error occurred while copying {infs[i]}: {e}")
                    failed += 1

            # Copy reference files
            for i, ref_path in enumerate(refs):
                try:
                    shutil.copy(ref_path, str(output_dirpath / f"{prefix}_{spk}_reference_audio_{i}.wav"))
                    succeeded += 1
                except (shutil.SameFileError, PermissionError, OSError) as e:
                    print(f"Error occurred while copying {ref_path}: {e}")
                    failed += 1

    print(f"Copied {succeeded} files, {failed} failed")


def main():
    args = parse_args()

    rename(
        sample(
            args.input_file,
            args.metadata,
            args.ref_file,
            args.num,
            args.indices,
        ),
        args.output_dir,
        args.prefix,
    )


if __name__ == "__main__":
    main()
