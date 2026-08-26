import argparse
import csv
import io
from typing import Optional

import chess
import chess.pgn
from datasets import load_dataset
from tqdm import tqdm

from huggingface_hub import list_repo_files


REQUIRED_COLUMNS = [
    "WhiteElo",
    "BlackElo",
    "Result",
    "Termination",
    "TimeControl",
    "movetext",
    "Event",
]


def parse_mainline_san(movetext: str) -> Optional[list[str]]:
    """
    Convert a PGN movetext string into a clean list of SAN moves.

    This strips move numbers, result tokens, and comments by letting python-chess
    parse the PGN instead of manually splitting on spaces.
    """
    if not movetext or not isinstance(movetext, str):
        return None

    handle = io.StringIO(movetext)
    game = chess.pgn.read_game(handle)
    if game is None:
        return None

    board = game.board()
    san_moves: list[str] = []

    try:
        for move in game.mainline_moves():
            san_moves.append(board.san(move))
            board.push(move)
    except Exception:
        return None

    return san_moves if san_moves else None

def convert_result(result : str) -> str:
    if result == "1-0":
        return "white"
    elif result == "0-1":
        return "black"
    else:
        return "draw"

def build_dataset(min_elo: int, max_games: int | None, output_csv: str) -> None:
    repo = "Lichess/standard-chess-games"
    files = list_repo_files(repo_id=repo, repo_type="dataset")

    data_files = [f for f in files if f.endswith(".parquet")]
    data_files.sort(reverse=True) #sort by newest first

    print("first 5 files")
    for f in data_files[:5]:
        print(f)

    dataset = load_dataset(
        repo,
        data_files=data_files,
        split="train",
        streaming=True,
    )

    dataset = dataset.select_columns(REQUIRED_COLUMNS)
    dataset = dataset.filter(
        lambda ex: ex["WhiteElo"] is not None
        and ex["BlackElo"] is not None
        and ex["WhiteElo"] >= min_elo
        and ex["BlackElo"] >= min_elo
        and ex["Termination"] == "Normal"
        and any(time_control in ex["Event"].lower() for time_control in ["classical", "blitz"])
    )

    kept = 0
    skipped = 0

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "moves",
                "white_elo",
                "black_elo",
                "winner",
                "termination",
                "time_control",
            ],
        )
        writer.writeheader()

        progress = tqdm(desc="Writing filtered games")
        for example in dataset:
            san_moves = parse_mainline_san(example["movetext"])
            if not san_moves:
                skipped += 1
                continue

            winner = convert_result(str(example["Result"]))

            writer.writerow(
                {
                    "moves": " ".join(san_moves),
                    "white_elo": example["WhiteElo"],
                    "black_elo": example["BlackElo"],
                    "winner": winner,
                    "termination": example["Termination"],
                    "time_control": example["TimeControl"],
                }
            )

            kept += 1
            progress.update(1)

            if max_games is not None and kept >= max_games:
                break

        progress.close()

    print(f"Saved {kept} games to {output_csv}")
    print(f"Skipped {skipped} games that could not be parsed cleanly")
    print("This CSV is compatible with the current chess-training.py because it includes a clean 'moves' column.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Filter the Hugging Face Lichess dataset by Elo and export a hf_games.csv compatible file."
    )
    parser.add_argument("--min-elo", type=int, default=1600, help="Minimum Elo (applied to both WhiteElo and BlackElo)")
    parser.add_argument("--max-games", type=int, default=50000, help="Maximum number of games to export")
    parser.add_argument("--output", type=str, default="hf_games.csv", help="Output CSV path")
    args = parser.parse_args()

    build_dataset(min_elo=args.min_elo, max_games=args.max_games, output_csv=args.output)
