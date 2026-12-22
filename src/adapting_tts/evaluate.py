"""
Evaluate inference results using MCD, SpeechBERTScore, UTMOSv2, and/or WER.

Some code taken from 
github.com/McGill-NLP/open-bible-tts/blob/main/utils/evaluate-tts.py

INPUT_FILE should be the result of inference or ground truth data. 
It should include columns:
    [speaker_id], audio, text, [inference]

Create new columns for results of evaluation under <SYSTEM_NAME>_<metric> and
save to OUTPUT_FILE. 

If OUTPUT_FILE already exists, tries to read it and evaluate only the rows
which do not have a value in the column of the corresponding metrics.

If "wer" is in METRICS, must include ASR-LANG with the 3-letter language code 
and 4-letter writing script code.

Usage:
    # Evaluate UTMOS and WER
    python evaluate.py \
        --input_file /path/to/inference.csv \
        --output_file /path/to/evaluated_results.csv \
        --metrics "utmos" "wer" \
        --system_name "voxcpm" \
        --asr-lang "yor_Latn"
"""

import argparse
import gc
from pathlib import Path

import torch
import torchaudio
import numpy as np
import pandas as pd


VALID_METRICS = ["mcd", "speechbertscore", "utmos", "wer"]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to CSV file with ground truth and inference files"
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to CSV file to save the results in"
    )

    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=VALID_METRICS,
        default=["utmos", "wer"],
        help=f"Metrics to compute, from {VALID_METRICS} (defaults to UTMOS and WER)",
    )

    parser.add_argument(
        "--system_name",
        type=str,
        default="tts",
        help="Prefix used for output column names",
    )
    
    # UTMOS-specific
    utmos_group = parser.add_argument_group("UTMOS options")
    utmos_group.add_argument(
        "--utmos-fold", 
        type=int, 
        default=0, 
        help="UTMOSv2 fold index (0–4)."
    )
    utmos_group.add_argument(
        "--utmos-batch-size", 
        type=int, 
        default=32
    )
    utmos_group.add_argument(
        "--utmos-num-workers", 
        type=int, 
        default=4
    )
    utmos_group.add_argument(
        "--utmos-num-repetitions",
        type=int,
        default=1,
        help="TTA repetitions for more stable UTMOS scores.",
    )

    # WER-specific
    wer_group = parser.add_argument_group("WER / ASR options")
    wer_group.add_argument(
        "--asr-lang",
        help="BCP-47 language codes for all languages in dataset (e.g. yor_Latn, ewe_Latn, ibo_Latn).",
    )
    wer_group.add_argument(
        "--asr-model-card",
        type=str,
        default="omniASR_LLM_1B_v2",
        help="Model card identifier for omnilingual ASR.",
    )

    # SpeechBERTScore-specific
    bert_group = parser.add_argument_group("SpeechBERTScore options")
    bert_group.add_argument(
        "--bertscore-model-type",
        type=str,
        default="wavlm-large",
        help="Backbone model for SpeechBERTScore.",
    )

    return parser.parse_args()


def load_and_resample(
    path: str, 
    target_sr: int = 16000
) -> np.ndarray:
    """Load a waveform and resample to *target_sr* if necessary."""
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform.squeeze().numpy()


def load_file(
    filename: str,
    required_cols: list
) -> pd.DataFrame|None:
    """Load output file if it exists (to continue evaluation), or input file."""
    # Check if file exists
    filepath = Path(filename)
    if not filepath.exists():
        print(f"Provided file {filename} does not exist")
        return None
    
    # Try to read
    try:
        df = pd.read_csv(filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Error reading provided file {filename}: {e}")
        return None

    # Make sure required columns exist
    invalid_cols = [c for c in required_cols if c not in df.columns]
    if invalid_cols:
        print(f"Required columns not found in provided file {filename}: {invalid_cols}")
        return None

    # Do not use if empty
    if df.empty:
        print(f"Provided file {filename} is empty")
        return None

    print(f"Read {len(df)} rows from {filename}")       
    return df


def free_memory() -> None:
    """Release Python objects and flush the CUDA/MPS allocator cache.

    Call this between metrics so that large models (e.g. SpeechBERTScore's
    WavLM, UTMOSv2, or the 7B ASR model) do not accumulate in memory and
    trigger the OOM killer when the next model tries to load.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def evaluate_mcd(
    df: pd.DataFrame, 
    sample_rate: int,
    system_name: str
) -> pd.DataFrame:
    """Mel Cepstral Distortion (lower is better, reference-based)."""
    col = f"{system_name}_mcd"
    if col not in df.columns:
        # Make column for results if doesnt exist
        print(f"Made column {col} for MCD scores")
        df[col] = np.nan
        df_to_eval = df.copy()
    else:
        # If column for results exists, get samples that have not been scored
        print(f"Column for MCD results {col} already exists")
        df_to_eval = df.loc[df[col].isna()]

    # Filter out invalid inference paths
    df_to_eval = df_to_eval[
        df_to_eval["inference"].notna() &
        (df_to_eval["inference"].astype(str).str.strip() != "")
    ]
        
    print(f"{len(df_to_eval)} samples to evaluate")
    if len(df_to_eval) == 0:
        return df

    from discrete_speech_metrics import MCD

    mcd_scorer = MCD(sr=sample_rate)

    # Read audio files and evaluate
    print("Evaluating MCD")
    failed = 0
    succeeded = 0
    for row in df_to_eval.itertuples():
        try:
            gt_wav = load_and_resample(row.audio, sample_rate)
            in_wav = load_and_resample(row.inference, sample_rate)
            df.at[row.Index, col] = mcd_scorer.score(gt_wav, in_wav)
            succeeded += 1
        except Exception as e:
            print(f"Row {row.Index} failed to evaluate: {e}")
            failed += 1

    print(f"Finished {succeeded} evaluations, {failed} failed")
    return df


def evaluate_speechbertscore(
    df: pd.DataFrame, 
    sample_rate: int, 
    system_name: str,
    model_type: str = "wavlm-large",
    layer: int|None = None,
    use_gpu: bool = True
) -> pd.DataFrame:
    """SpeechBERTScore precision (higher is better, reference-based)."""
    col = f"{system_name}_speechbertscore_{model_type}"
    if col not in df.columns:
        # Make column for results if doesnt exist
        print(f"Made column {col} for BERTScore scores")
        df[col] = np.nan
        df_to_eval = df.copy()
    else:
        # If column for results exists, get samples that have not been scored
        print(f"Column for BERTScore results {col} already exists")
        df_to_eval = df.loc[df[col].isna()]
    
    # Filter out invalid inference paths
    df_to_eval = df_to_eval[
        df_to_eval["inference"].notna() &
        (df_to_eval["inference"].astype(str).str.strip() != "")
    ]

    print(f"{len(df_to_eval)} samples to evaluate")
    if len(df_to_eval) == 0:
        return df

    from discrete_speech_metrics import SpeechBERTScore

    scorer = SpeechBERTScore(
        sr=sample_rate, model_type=model_type, layer=layer, use_gpu=use_gpu,
    )

    print("Evaluating BERTScore")
    succeeded = 0
    failed = 0
    with torch.inference_mode():
        for row in df_to_eval.itertuples():
            try:
                gt_wav = load_and_resample(row.audio, sample_rate)
                in_wav = load_and_resample(row.inference, sample_rate)
                precision, _, _ = scorer.score(gt_wav, in_wav)
                df.at[row.Index, col] = precision
                succeeded += 1
            except Exception as e:
                print(f"Row {row.Index} failed to evaluate: {e}")
                failed += 1

    print(f"Finished {succeeded} evaluations, {failed} failed")
    return df


def evaluate_utmos(
    df: pd.DataFrame,
    system_name: str,
    fold: int = 0,
    num_repetitions: int = 1,
    predict_dataset: str = "sarulab",
    device: str = "cuda:0",
    batch_size: int = 32,
    num_workers: int = 4
) -> pd.DataFrame:
    """UTMOSv2 predicted MOS (higher is better, non-reference, batched)."""
    col = f"{system_name}_utmos"
    if col not in df.columns:
        # Make column for results if doesnt exist
        print(f"Made column {col} for UTMOS scores")
        df[col] = np.nan
        df_to_eval = df.copy()
    else:
        # If column for results exists, get samples that have not been scored
        print(f"Column for UTMOS results {col} already exists")
        df_to_eval = df.loc[df[col].isna()]

    # Filter out invalid inference paths
    df_to_eval = df_to_eval[
        df_to_eval["inference"].notna() &
        (df_to_eval["inference"].astype(str).str.strip() != "")
    ]

    print(f"{len(df_to_eval)} samples to evaluate")
    if len(df_to_eval) == 0:
        return df
    
    import utmosv2

    model = utmosv2.create_model(pretrained=True, fold=fold)

    # Evaluate all remaining files
    try:
        # Get folder and list of filenames (WITHOUT .wav extension) to evaluate
        sample_audio = str(df_to_eval.loc[0, "inference"])
        inference_dir = Path(sample_audio).parent
        df_to_eval = df_to_eval.assign(
            inference_filename = df_to_eval.loc[:, "inference"].apply(
                lambda x: Path(x).stem
            )
        )
        results = model.predict(
            input_dir=inference_dir,
            val_list=df_to_eval.loc[:, "inference_filename"].to_list(),
            predict_dataset=predict_dataset,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            num_repetitions=num_repetitions
        )
        print(f"Finished {len(df_to_eval)} evaluations")

        # Make dict {inference_filename : predicted_mos}
        mos_by_fname = {
            Path(r["file_path"]).stem: r["predicted_mos"]
            for r in results
        }

        # Use dict to add predicted MOS to correct rows
        for row in df_to_eval.itertuples():
            fname = row.inference_filename
            if fname in mos_by_fname:
                df.at[row.Index, col] = mos_by_fname[fname]

    except Exception as e:
        print(f"Error occurred while evaluating: {e}")

    return df


def normalise_for_wer(text: str) -> str:
    """Unicode normalisation (NFD)"""
    import unicodedata

    text = text.casefold()
    nfd = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in nfd)
    out: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S")):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def evaluate_wer(
    df: pd.DataFrame,
    system_name: str,
    lang: str,
    asr_model_card: str = "omniASR_LLM_1B_v2",
) -> pd.DataFrame:
    """Word Error Rate via omnilingual ASR (lower is better, non-reference, batched)."""
    hyp_col = f"{system_name}_asr_hyp"
    if hyp_col not in df.columns:
        print(f"Made column {hyp_col}")
        df[hyp_col] = pd.Series([""] * len(df), dtype="object")

    wer_col = f"{system_name}_wer"
    if wer_col not in df.columns:
        # Make column for results if doesnt exist
        print(f"Made column {wer_col} for WER scores")
        df[wer_col] = np.nan
    else:
        print(f"Column for WER scores {wer_col} already exists")    

    df_to_eval = df.loc[df[wer_col].isna()]

    # Filter out invalid inference paths
    df_to_eval = df_to_eval[
        df_to_eval["inference"].notna() &
        (df_to_eval["inference"].astype(str).str.strip() != "")
    ]

    print(f"{len(df_to_eval)} samples to evaluate")
    if len(df_to_eval) == 0:
        return df
    
    import jiwer
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    pipeline = ASRInferencePipeline(model_card=asr_model_card)
    print("ASR pipeline ready.")

    # Get samples that have not been scored
    print("Evaluating ASR-WER")
    failed = 0
    succeeded = 0
    for row in df_to_eval.itertuples():
        try:
            hyp = pipeline.transcribe(
                [row.inference],
                lang=[lang], 
                batch_size=1
            )[0]
            
            df.at[row.Index, hyp_col] = hyp
            ref = row.text
            ref_norm = normalise_for_wer(str(ref))
            hyp_norm = normalise_for_wer(str(hyp))
            df.at[row.Index, wer_col] = (
                jiwer.wer(ref_norm, hyp_norm) if ref_norm else np.nan
            )
            succeeded += 1
        except Exception as e:
            print(f"Row {row.Index} failed to evaluate: {e}")
            failed += 1

    print(f"Finished {succeeded} evaluations, {failed} failed")
    return df


def main():
    args = parse_args()

    # Check for language code if evaluating WER
    if "wer" in args.metrics and args.asr_lang is None:
        raise ValueError(f"Must include --asr-lang flag if evaluating WER")

    # Try output file
    df = load_file(args.output_file, ["audio", "text", "inference"])

    if df is None:
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)

        # Try input file
        df = load_file(args.input_file, ["audio", "text"])
        if df is None:
            return
        
        # If there is no inference audio, evaluate the ground truth
        if "inference" not in df.columns:
            print("Evaluating column `audio` since column `inference` not found")
            df["inference"] = df["audio"]
        else:
            print("Evaluating column `inference`")

        # Drop unnecessary columns
        if "speaker_id" in df.columns:
            df = df[["speaker_id", "audio", "text", "inference"]].copy()
        else:
            df = df[["audio", "text", "inference"]].copy()

    # Auto-detect device
    if torch.cuda.is_available():
        device = "cuda:0"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    use_gpu = device.startswith("cuda") or device == "mps"
    print(f"Using device: {device}")
    
    # Get speech rate from ground truth audio
    sample_audio = str(df.loc[0, "audio"])
    _, sample_rate = torchaudio.load(sample_audio)

    # Run evaluations for specified metrics
    if "mcd" in args.metrics:
        print(f"\n{'='*60}\n  Metric: MCD\n{'='*60}")
        df = evaluate_mcd(
            df=df, 
            sample_rate=sample_rate,
            system_name=args.system_name
        )
        free_memory()
        df.to_csv(args.output_file, index=False)

    if "speechbertscore" in args.metrics:
        print(f"\n{'='*60}\n  Metric: SpeechBERTScore ({args.bertscore_model_type})\n{'='*60}")
        df = evaluate_speechbertscore(
            df=df,
            sample_rate=sample_rate,
            system_name=args.system_name,
            model_type=args.bertscore_model_type,
            use_gpu=use_gpu
        )
        free_memory()
        df.to_csv(args.output_file, index=False)

    if "utmos" in args.metrics:
        print(f"\n{'='*60}\n  Metric: UTMOS\n{'='*60}")
        df = evaluate_utmos(
            df=df,
            system_name=args.system_name,
            fold=args.utmos_fold,
            num_repetitions=args.utmos_num_repetitions,
            predict_dataset="sarulab",
            device=device,
            batch_size=args.utmos_batch_size,
            num_workers=args.utmos_num_workers
        )
        free_memory()
        df.to_csv(args.output_file, index=False)

    if "wer" in args.metrics:
        print(f"\n{'='*60}\n  Metric: WER (lang={args.asr_lang})\n{'='*60}")
        df = evaluate_wer(
            df=df,
            system_name=args.system_name,
            lang=args.asr_lang,
            asr_model_card=args.asr_model_card
        )
        free_memory()

    # Save dataset
    df.to_csv(args.output_file, index=False)


if __name__ == "__main__":
    main()
