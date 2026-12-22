"""
Run inference/synthesize audios using CosyVoice model.

Load model from MODEL_DIR. Generate audios from the text samples given in
INPUT_FILE and save them to subfolder inference_audio in OUTPUT_DIR.
The input file should contain columns:
    speaker_id, audio, text

Aattempt to use voice cloning with the reference audios in REF_FILE. 
Assumes all speakers in the samples have a reference audio.
It should contain columns:
    speaker_id, audio, text
If INSTRUCT is given, adds it to the prompt. Otherwises, uses the default
instruction text, "You are a helpful assistant.<|endofprompt|>".

Create a copy of INPUT_FILE with a new column named inference containing 
the path of each generated audio, and save it to inference.csv in OUTPUT_DIR.

Usage:
    # Pretrained or full-finetuned model
    python cosyvoice_infer.py \
        --matcha_tts_path ${SCRATCH}/cosyvoice/CosyVoice/third_party/Matcha-TTS \
        --output_dir /path/to/save/outputs/ \
        --input_file /path/to/test_data.csv \
        --ref_file /path/to/reference_audios.csv \
        --model_dir /path/to/model/dir
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--matcha_tts_path",
        type=str,
        default="third_party/Matcha-TTS",
        help="Path to Matcha TTS model required by CosyVoice (should be included in the repo)."
    )

    parser.add_argument(
        "--output_dir", 
        type=str,
        required=True,
        help="Directory where generated WAVs are saved."
    )

    parser.add_argument(
        "--input_file", 
        type=str,
        required=True,
        help="Path to CSV containing metadata of samples to generate"
    )

    parser.add_argument(
        "--ref_file", 
        type=str,
        required=True,
        help="Path to CSV containing reference audios"
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help=f"Path to base or full-finetuned model directory"
    )

    parser.add_argument(
        "--instruct",
        default="You are a helpful assistant.<|endofprompt|>",
        help="CosyVoice3 instruct prefix"
    )

    return parser.parse_args()


def cosyvoice_load_model(model_dirname: str) -> AutoModel:
    """
    Load model from given path. 
    """
    if not Path(model_dirname).exists():
        raise FileNotFoundError(f"Model directory {model_dirname} does not exist")

    print(f"Loading model from {model_dirname}")
    return AutoModel(model_dir=model_dirname)


def cosyvoice_load_refs(
    model: AutoModel,
    ref_filename: str,
    instruct: str
) -> set:
    """
    Adds zero shot speakers to model, identified by speaker_id. Return
    a set of registered speaker IDs.
    """
    speakers = set()
    if not ref_filename:
        return speakers

    # Make sure file exists
    ref_filepath = Path(ref_filename)
    if not ref_filepath.exists():
        print(f"Ref audio file {ref_filename} does not exist, proceeding without references")
        return speakers

    try:
        ref_df = pd.read_csv(ref_filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Could not read ref audio file {ref_filename}: {e}")
        return speakers

    # Make sure required columns exist
    required_cols = ["speaker_id", "audio", "text"]
    missing_cols = [c for c in required_cols if c not in ref_df.columns]
    if missing_cols:
        print(f"Required column(s) missing from reference CSV: {missing_cols}")
        return speakers

    # Make sure there are ref audios
    if ref_df.empty:
        print(f"Ref audio file {ref_filename} is empty, proceeding without references")
        return speakers

    # Prevent duplicates
    ref_df = ref_df.dropna(subset=["speaker_id", "audio"]).drop_duplicates(subset=["speaker_id"])

    # Check if prompt instruction has <|endofprompt|>
    if not instruct.endswith("<|endofprompt|>"):
        instruct = instruct.replace("<|endofprompt|>", "") + "<|endofprompt|>"

    for row in ref_df.itertuples():
        model.add_zero_shot_spk(
            instruct + str(row.text), str(row.audio), str(row.speaker_id)
        )
        speakers.add(str(row.speaker_id))

    return speakers

    
def cosyvoice_inference(
    model: AutoModel,
    input_filename: str,
    output_dirname: str,
    ref_speakers: set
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
    if not ref_speakers:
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
                # Add voice cloning prompt if available
                speaker_id = str(row.speaker_id)
                if speaker_id in ref_speakers:    
                    generated = model.inference_zero_shot(
                        str(row.text), 
                        '', 
                        '', 
                        zero_shot_spk_id=speaker_id,
                        text_frontend=False,
                        stream=False
                    )
                    chunks = [j["tts_speech"] for j in generated]
                    if not chunks:
                        raise RuntimeError("Model yielded no audio")

                    speech = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
                    torchaudio.save(str(tmp_path), speech, model.sample_rate, format="WAV")
                    tmp_path.replace(audio_path)
                else:
                    e = f"Reference audio not found for speaker {row.speaker_id}"
                    print(e)
                    failed["index"].append(i)
                    failed["text"].append(row.text)
                    failed["err"].append(e)
                    output_paths.append("")
                    continue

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
    
    sys.path.append(args.matcha_tts_path)

    model = cosyvoice_load_model(args.model_dir)
    speakers = cosyvoice_load_refs(model, args.ref_file, args.instruct)
    cosyvoice_inference(model, args.input_file, args.output_dir, speakers)


if __name__ == "__main__":
    main()
