# AlphaChess - Linux Setup

## Install Stockfish

**Ubuntu/Debian:**
```bash
sudo apt install stockfish
```

**CachyOS/Arch:**
```bash
yay -S stockfish
```

## Install Python dependencies

**NVIDIA GPU:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas python-chess tqdm datasets onnxruntime-gpu onnx
```

**AMD GPU (ROCm):**
```bash
python3 -m venv venv
source venv/bin/activate
# install torch with ROCm support per your ROCm version - see pytorch.org/get-started
pip install numpy pandas python-chess tqdm datasets onnxruntime-rocm onnx
```

**CPU only:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install torch
pip install numpy pandas python-chess tqdm datasets onnxruntime onnx
```

## Activate venv (every new terminal)
```bash
source venv/bin/activate
```

## Optional: add Hugging Face data
```bash
python prepare_hf_lichess.py --min-elo 1600 --max-games 50000 --output hf_games.csv
python combine_chess_datasets.py --kaggle games.csv --hf hf_games.csv --output combined_games.csv
mv games.csv games_backup.csv
mv combined_games.csv games.csv
```

## Train model
```bash
mkdir -p processed_data models
python chess-training.py --overwrite
```

## Run evaluation against Stockfish
```bash
python model-evaluation.py
```

## Run RL self-play
```bash
python mcts.py --numgames 100 --numcores 10
```
