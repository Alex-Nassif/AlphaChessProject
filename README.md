# AlphaChess
Supervised Learning + Reinforcement Learning to explore the extent of chess ai bots.

To run the code:

to install dependencies:
````
uv sync
````
To add Hugging Face data, choose min elo and maximum number of games added to dataset:
````
uv run python prepare_hf_lichess.py --min-elo 1600 --max-games 50000 --output hf_games.csv
uv run python combine_chess_datasets.py --kaggle games.csv --hf hf_games.csv --output combined_games.csv
````
Replace the old dataset with the new combined dataset:
````
ren games.csv games_backup.csv
ren combined_games.csv games.csv
````
to train model:
````
uv run .\chess-training.py
````

to run the model against the Stockfish engine:
````
uv run .\model-evaluation.py
````
