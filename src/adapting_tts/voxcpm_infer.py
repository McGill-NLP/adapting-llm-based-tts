"""
Run inference/synthsize audios using VoxCPM model.

Load pretrained or local base model from MODEL_DIR (defaults to 
openbmb/VoxCPM2) and optionally apply LoRA weights from LORA_DIR. Generate 
audios from the text samples given in INPUT_FILE and save them to subfolder 
inference_audio in OUTPUT_DIR.
The input file should contain columns:
    speaker_id, audio, text

If REF_FILE is provided, attempt to use voice cloning with the reference
audios in REF_FILE. Assumes all speakers in the samples have a reference audio.
It should contain columns:
    speaker_id, audio

Create a copy of INPUT_FILE with a new column named inference containing 
the path of each generated audio, and save it to inference.csv in OUTPUT_DIR.

Usage:
    # Pretrained model
    python voxcpm_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/reference_audios.csv

    # LoRA finetuned model
    python voxcpm_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/reference_audios.csv \
        --lora_dir /path/to/lora/checkpoint/

    # Fully finetuned model
    python voxcpm_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/reference_audios.csv \
        --model_dir /path/to/base/model/
"""

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
from voxcpm import VoxCPM

DEFAULT_MODEL = "openbmb/VoxCPM2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument(
        "--output_dir", 
        type=str,
        required=True,
        help="Path to directory where generated WAVs are saved"
    )

    p.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to CSV containing metadata of samples to generate"
    )

    p.add_argument(
        "--ref_file", 
        type=str,
        help="Path to CSV containing reference audios"
    )

    p.add_argument(
        "--lora_dir",
        type=str,
        help="Path to LoRA weights checkpoint directory"
    )

    p.add_argument(
        "--model_dir",
        type=str,
        help=f"Path to base or full-finetuned model directory (defaults to {DEFAULT_MODEL})"
    )

    return p.parse_args()


def voxcpm_load_model(
    model_dirname: str|None,
    lora_dirname: str|None
) -> VoxCPM:
    """
    Load model from given path or from pretrained model, and load LoRA weights
    if given.
    """
    # If provided model directories not found, do not run inference
    if model_dirname and not Path(model_dirname).exists():
        raise FileNotFoundError(f"Model directory {model_dirname} does not exist")
    if lora_dirname and not Path(lora_dirname).exists():
        raise FileNotFoundError(f"LoRA directory {lora_dirname} does not exist")

    # Load model with lora weights if given
    base_model = model_dirname if model_dirname else DEFAULT_MODEL
    if lora_dirname:
        print(f"Loading model from {base_model} and applying LoRA from {lora_dirname}")
        return VoxCPM.from_pretrained(
            base_model,
            lora_weights_path=lora_dirname
        )
    # Otherwise just load model
    print(f"Loading model from {base_model}")
    return VoxCPM.from_pretrained(base_model)


def voxcpm_load_refs(
    ref_filename: str|None
) -> dict:
    """
    Make dictionary that maps speaker_id to reference audio path.
    Return an empty dict if ref audio file is not provided or fails to load.
    """
    if not ref_filename:
        return {}

    # Make sure file exists
    ref_filepath = Path(ref_filename)
    if not ref_filepath.exists():
        print(f"Ref audio file {ref_filename} does not exist, proceeding without references")
        return {}

    try:
        ref_df = pd.read_csv(ref_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Could not read ref audio file {ref_filename}: {e}")
        return {}

    # Make sure required columns exist
    required_cols = ["speaker_id", "audio"]
    missing_cols = [c for c in required_cols if c not in ref_df.columns]
    if missing_cols:
        print(f"Required column(s) missing from reference CSV: {missing_cols}")
        return {}

    # Make sure there are ref audios
    if ref_df.empty:
        print(f"Ref audio file {ref_filename} is empty, proceeding without references")
        return {}

    # Prevent duplicates
    ref_df = ref_df.dropna(subset=["speaker_id", "audio"]).drop_duplicates(subset=["speaker_id"])
    ref_dict = dict(zip(ref_df["speaker_id"].astype(str), ref_df["audio"].astype(str)))
    
    print(f"Loaded {len(ref_dict)} reference speakers from {ref_filepath}")
    return ref_dict


def voxcpm_inference(
    model: VoxCPM,
    input_filename: str,
    output_dirname: str,
    ref_audios: dict
) -> None:
    """
    Synthesize audio to given folder.
    """
    # Read test dataset
    input_filepath = Path(input_filename)
    if not input_filepath.exists():
        print(f"Metadata file {input_filename} does not exist")
        return

    try:
        df = pd.read_csv(input_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Could not read metadata file {input_filename}: {e}")
        return

    cols = ["speaker_id", "audio", "text"]
    invalid_cols = [c for c in cols if c not in df.columns]
    if invalid_cols:
        print(f"Required column(s) missing from metadata CSV: {invalid_cols}")
        return
    
    print(f"Got {len(df)} test samples from {input_filename}")

    # Make output folder
    output_dirpath = Path(output_dirname)
    audio_dirpath = output_dirpath / "inference_audio"
    audio_dirpath.mkdir(parents=True, exist_ok=True)

    # Check if using reference audios (voice cloning)
    if not ref_audios:
        print("No reference audios found, not using voice cloning")
    else:
        print("Using voice cloning")

    output_paths = []
    succeeded = 0
    failed = {
        "index": [],
        "text": [],
        "err": []
    }
    print("Synthesizing audios")
    for i, row in enumerate(df.itertuples()):
        file_stem = str(row.id) if "id" in df.columns else f"{i:05d}" # backwards compatibility
        audio_path = audio_dirpath / f"{file_stem}.wav"
    
        if not audio_path.exists():
            tmp_path = audio_path.with_suffix(".tmp.wav")
            try:
                # Generation prompt
                gen_kwargs = {"text": str(row.text)}

                # Add voice cloning prompt if available
                if ref_audios:
                    ref = ref_audios.get(str(row.speaker_id))
                    if ref:
                        gen_kwargs["reference_wav_path"] = ref
                    else:
                        print(f"Ref audio not found for sample {i}")

                wav = model.generate(**gen_kwargs)
                sf.write(str(tmp_path), wav, model.tts_model.sample_rate, format="WAV")
                tmp_path.replace(audio_path)

            except Exception as e:
                print(f"Error when generating or saving sample {i}: {e}")
                failed["index"].append(i)
                failed["text"].append(row.text)
                failed["err"].append(str(e)[:120])
                output_paths.append("")
                if tmp_path.exists():
                    tmp_path.unlink()
                continue

        output_paths.append(str(audio_path))
        succeeded += 1

        if i % 100 == 0:
            print(f"...{i} done")
        
    print(f"Synthesized {succeeded} audios, {len(failed['index'])} failed")
    # Save fail cases if there are any
    if len(failed['index']) > 0:
        failed_filepath = output_dirpath / "failed.csv"
        pd.DataFrame.from_dict(failed).to_csv(str(failed_filepath))
        print(f"Saved failed sample information to {failed_filepath}")

    # Save new data
    df["inference"] = output_paths
    output_filepath = output_dirpath / "inference.csv"
    if output_filepath.exists():
        print(f"Output file {output_filepath} already exists, overwriting")
    df.to_csv(str(output_filepath), index=False)
    print(f"Saved metadata to {output_filepath}")


def main():
    args = parse_args()

    model = voxcpm_load_model(args.model_dir, args.lora_dir)
    refs = voxcpm_load_refs(args.ref_file)
    voxcpm_inference(model, args.input_file, args.output_dir, refs)


if __name__ == "__main__":
    main()