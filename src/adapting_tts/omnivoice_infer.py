"""
Run inference/synthesize audios using OmniVoice model.

Load pretrained or local base model from MODEL_DIR (defaults to k2-fsa/OmniVoice)
and optionally apply LoRA weights from LORA_DIR. Generate audios from the 
text samples given in INPUT_FILE and save them to subfolder inference_audio in 
OUTPUT_DIR.
The input file should contain columns:
    speaker_id, audio, text

If REF_FILE is provided, attempt to use voice cloning with the reference
audios in REF_FILE. Assumes all speakers in the samples have a reference audio.
It should contain columns:
    speaker_id, audio, text

Create a copy of INPUT_FILE with a new column named inference containing 
the path of each generated audio, and save it to inference.csv in OUTPUT_DIR.

Usage:
    # Pretrained model
    python omnivoice_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/ref_audios.csv

    # LoRA finetuned model
    python omnivoice_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/ref_audios.csv \
        --lora_dir /path/to/lora/checkpoint/

    # Full finetuned model
    python omnivoice_infer.py \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/ref_audios.csv \
        --model_dir /path/to/base/model/
"""

import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from omnivoice import OmniVoice
from omnivoice.utils.lora import load_lora_adapter

DEFAULT_MODEL = "k2-fsa/OmniVoice"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument(
        "--output_dir",
        type=str, 
        required=True,
        help="Directory where generated WAVs are saved"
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


def detect_device() -> str:
    if torch.cuda.is_available():
        device = "cuda:0"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    # use_gpu = device.startswith("cuda") or device == "mps"
    print(f"Using device {device}")
    return device


def omnivoice_load_model(
    model_dirname: str|None,
    lora_dirname: str|None
) -> OmniVoice:
    """
    Load model from given path or from pretrained model, and load LoRA weights
    if given.    
    """
    # Detect device
    device = detect_device()
    
    # If provided model directories not found, do not run inference
    if model_dirname and not Path(model_dirname).exists():
        raise FileNotFoundError(f"Model directory {model_dirname} does not exist")
    if lora_dirname and not Path(lora_dirname).exists():
        raise FileNotFoundError(f"LoRA directory {lora_dirname} does not exist")

    # Load model with lora weights if given
    base_model = model_dirname if model_dirname else DEFAULT_MODEL
    if lora_dirname:
        print(f"Loading model from {base_model} and applying LoRA from {lora_dirname}")
        model = OmniVoice.from_pretrained(
            base_model,
            device_map=device,
            dtype=torch.float16
        )
        model = load_lora_adapter(model, lora_dirname, merge=True)
        return model

    # Otherwise just load model
    print(f"Loading model from {base_model}")
    return OmniVoice.from_pretrained(
        base_model,
        device_map=device,
        dtype=torch.float16
    )


def omnivoice_load_refs(
    model: OmniVoice,
    ref_filename: str
) -> dict:
    """
    Make dictionary that maps speaker_id to model voice cloning prompts.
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
    required_cols = ["speaker_id", "audio", "text"]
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

    prompt_dict = {}
    for row in ref_df.itertuples():
        prompt = model.create_voice_clone_prompt(
            ref_audio=str(row.audio), 
            ref_text=str(row.text)
        )
        prompt_dict[str(row.speaker_id)] = prompt
    print(f"Created {len(prompt_dict)} voice clone prompts from {ref_filename}")

    return prompt_dict


def omnivoice_inference(
    model: OmniVoice,
    input_filename: str,
    output_dirname: str,
    ref_prompts: dict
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
    if not ref_prompts:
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
                if ref_prompts:
                    ref = ref_prompts.get(str(row.speaker_id))
                    if ref:
                        gen_kwargs["voice_clone_prompt"] = ref
                    else:
                        print(f"Ref audio not found for sample {i}")

                wav = model.generate(**gen_kwargs)
                sf.write(str(tmp_path), wav[0], 24000, format="WAV")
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

    model = omnivoice_load_model(args.model_dir, args.lora_dir)
    voice_prompts = omnivoice_load_refs(model, args.ref_file)
    omnivoice_inference(model, args.input_file, args.output_dir, voice_prompts)


if __name__ == "__main__":
    main()