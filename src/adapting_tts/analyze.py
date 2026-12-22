"""
Summarize evaluation results.

Calculate the mean and standard deviation of metrics from the COLUMNS in the 
given files. The columns given must be numerical or able to be converted to 
numerical type. The columns should exist in all the files.

Saves results to OUTPUT_FILE. Each row is labelled by the given identifier 
and contains its summarized results. The columns have the suffix
_mean or _std. 

Usage:
    python analyze.py \
        --input_file /path/to/eval_results_1.csv label1 \
        --input_file /path/to/eval_results_2.csv label2 \
        --output_file /path/to/save/summary.csv \
        --columns "wer" "utmos"
"""

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        nargs=2,
        metavar=("INPUT_FILE", "IDENTIFIER"),
        action="append",
        type=str,
        required=True,
        help="Path to input CSV file, and the identifier that it will be shown under in output"
    )

    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to output CSV file"
    )

    parser.add_argument(
        "--columns",
        nargs="+",
        type=str,
        required=True,
        help="Columns to analyze, separated by spaces"
    )

    return parser.parse_args()


def summarise_mean_std(
    filename: str, 
    identifier: str, 
    cols: list
) -> pd.DataFrame|None:
    """
    Get the mean and std of columns and make into dataframe with 1 row.
    """
    # Make sure file can be read
    if not Path(filename).exists():
        print(f"File {filename} does not exist, skipping")
        return None
    try:
        df = pd.read_csv(filename)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as e:
        print(f"Could not read file {filename}: {e}")
        return None

    print(f"Summarizing {filename}")

    # Only get columns that file has
    invalid_cols = [c for c in cols if c not in df.columns]
    if len(invalid_cols) > 0:
        print(f"Required column(s) are not in file: {invalid_cols}")
    
    valid_cols = [c for c in cols if c in df.columns]
    if len(valid_cols) == 0:
        print(f"None of the required columns are in file, skipping")
        return None

    df[valid_cols] = df[valid_cols].apply(pd.to_numeric, errors="coerce")

    # Get mean and standard deviation dataframes
    means = df[valid_cols].mean().to_frame().T
    stddevs = df[valid_cols].std().to_frame().T

    # Merge them
    summarized_df = means.join(stddevs, lsuffix="_mean", rsuffix="_std")
    summarized_df.insert(0, "Data", identifier)

    return summarized_df


def save_results(
    dfs: list,
    output_filename: str
) -> None:
    """
    Concatenate dataframes and append to output file.
    """

    # Make sure there are results to add
    if not dfs:
        print("No valid data to summarize, skipping output write")
        return

    print(f"Concatenating {len(dfs)} summarized files")
    final_df = pd.concat(dfs, ignore_index=True)

    # Read existing file or create new file as needed
    output_path = Path(output_filename)
    existing_df = None

    if not output_path.exists():
        print(f"Creating new output file {output_filename}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        try:
            print(f"Output file {output_filename} exists, adding new results")
            existing_df = pd.read_csv(output_filename)
        except pd.errors.EmptyDataError:
            print(f"Output file {output_filename} exists but is empty, overwriting")
        except (pd.errors.ParserError, OSError) as e:
            print(f"Output file {output_filename} exists but could not be read: {e}")
            return

    # Save to file
    if existing_df is not None:
        combined_df = pd.concat([existing_df, final_df], ignore_index=True)
    else:
        combined_df = final_df

    combined_df.to_csv(output_path, index=False)


def main():
    args = parse_args()

    summarized_dfs = []

    for input_filename, identifier in args.input_file:
        df = summarise_mean_std(input_filename, identifier, args.columns)
        if df is not None:
            summarized_dfs.append(df)

    save_results(summarized_dfs, args.output_file)


if __name__ == "__main__":
    main()
