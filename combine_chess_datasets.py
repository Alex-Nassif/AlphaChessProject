import argparse
import pandas as pd


def load_kaggle_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "moves" not in df.columns:
        raise ValueError("Kaggle CSV must contain a 'moves' column")

    df = df.copy()
    df["source"] = "kaggle"
    return df


def load_hf_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "moves" not in df.columns:
        raise ValueError("Hugging Face CSV must contain a 'moves' column")

    df = df.copy()

    rename_map = {
        "white_elo": "white_rating",
        "black_elo": "black_rating",
        "result": "victory_status",
        "time_control": "increment_code",
    }
    df = df.rename(columns=rename_map)
    df["source"] = "huggingface"

    return df


def combine_datasets(kaggle_path: str, hf_path: str, output_path: str, dedupe_on_moves: bool) -> None:
    kaggle_df = load_kaggle_csv(kaggle_path)
    hf_df = load_hf_csv(hf_path)

    all_columns = sorted(set(kaggle_df.columns).union(set(hf_df.columns)))
    kaggle_df = kaggle_df.reindex(columns=all_columns)
    hf_df = hf_df.reindex(columns=all_columns)

    combined = pd.concat([kaggle_df, hf_df], ignore_index=True)

    combined = combined.dropna(subset=["moves"])
    combined["moves"] = combined["moves"].astype(str).str.strip()
    combined = combined[combined["moves"] != ""]

    if dedupe_on_moves:
        combined = combined.drop_duplicates(subset=["moves"])

    combined.to_csv(output_path, index=False)

    print(f"Saved combined CSV to {output_path}")
    print(f"Kaggle rows: {len(kaggle_df)}")
    print(f"Hugging Face rows: {len(hf_df)}")
    print(f"Combined rows written: {len(combined)}")
    print("This file remains compatible with chess-training.py because it includes a clean 'moves' column.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine the Kaggle chess CSV with a filtered Hugging Face chess CSV into one training file."
    )
    parser.add_argument("--kaggle", default="games.csv", help="Path to the Kaggle CSV")
    parser.add_argument("--hf", default="hf_games.csv", help="Path to the filtered Hugging Face CSV")
    parser.add_argument("--output", default="combined_games.csv", help="Path to the combined output CSV")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep duplicate games instead of removing duplicate rows based on the moves column",
    )
    args = parser.parse_args()

    combine_datasets(
        kaggle_path=args.kaggle,
        hf_path=args.hf,
        output_path=args.output,
        dedupe_on_moves=not args.keep_duplicates,
    )
