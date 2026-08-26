import sys
import chess
import chess.engine
import chess.pgn
from model_utils import ChessNet, board_to_tensor
import torch
import pickle
import os
import math
import onnx
import onnxruntime as ort
from mcts import MonteCarloTreeSearchNode
from alphaZeroEncoding import move_to_index, index_to_move
import numpy as np

MODEL_PATH = "models/chess_model.pth"
# VOCAB_PATH = "move_vocab.pkl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device: ", device)


class TorchSession:
    def __init__(self, device):
        self.device = device
        self.model = ChessNet().to(device)
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def run(self, output_names, input_feed):
        x = torch.tensor(input_feed['input']).float().to(self.device)
        with torch.no_grad():
            out = self.model(x)
        return [out['policy'].cpu().numpy(), out['value'].cpu().numpy()]


try:
    session = ort.InferenceSession("models/chess_model.onnx", providers=['CUDAExecutionProvider', 'ROCMExecutionProvider', 'CPUExecutionProvider'])
    session.run(None, {'input': np.zeros((1, 19, 8, 8), dtype=np.float32)})
except Exception as e:
    print(f"ONNX failed ({e}), falling back to PyTorch on {device}")
    session = TorchSession(device)


# with open(VOCAB_PATH, "rb") as f:
#     move_to_idx, idx_to_move = pickle.load(f)

# MOVE_COUNT = len(move_to_idx)

# model = ChessNet(MOVE_COUNT)
# model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
# model.to(device)
# model.eval()


# def predict_move(board):
#     tensor = board_to_tensor(board)
#     x = torch.tensor(tensor).unsqueeze(0).to(device)

#     with torch.no_grad():
#         y = model(x)
#         logits = y["policy"]
#         probs = torch.softmax(logits, dim=1)
#         ranked = torch.argsort(probs, descending=True)

#     for idx in ranked[0]:
#         move_san = idx_to_move[idx.item()]
#         try:
#             move = board.parse_san(move_san)
#             if move in board.legal_moves:
#                 return move
#         except:
#             continue

#     return list(board.legal_moves)[0]




os.makedirs("games", exist_ok=True)

# https://chess.stackexchange.com/questions/29860/is-there-a-list-of-approximate-elo-ratings-for-each-stockfish-level

NUM_GAMES = 50
STOCKFISH_LEVEL = 1
STOCKFISH_ELO = 1490
Score = []

stockfish_path = "stockfish/stockfish-windows-x86-64-avx2.exe" if sys.platform == "win32" else "stockfish"
engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
engine.configure({"Skill Level": STOCKFISH_LEVEL})

print("="*40)
print("Model as White")
print("="*40)
for game_num in range(1, NUM_GAMES + 1):

    # if you'd like to add batching it shouldn't be too difficult
    # check out mcts.py for inspiration

    board = chess.Board()
    game = chess.pgn.Game()
    node = game

    while not board.is_game_over():
        if board.turn: 
            root = MonteCarloTreeSearchNode(state=board)
            best_child = root.best_action(session, sim_no=3200, temp=0.0) #temp = 0, no exploration
            move = best_child.parent_action
        else: 
            move = engine.play(board, chess.engine.Limit(nodes=5000)).move

        board.push(move)
        node = node.add_variation(move)

    pgn_filename = f"games/game_white_{game_num}.pgn"
    with open(pgn_filename, "w") as f:
        f.write(str(game))

    if board.result() == "1-0":
        Score += [1]
    elif board.result() == "1/2-1/2":
        Score += [0.5]
    else:
        Score += [0]

    print(f"Game {game_num} finished. Result: {board.result()} - saved to {pgn_filename}")

print("="*40)
print("Model as Black")
print("="*40)
for game_num in range(1, NUM_GAMES + 1):
    board = chess.Board()
    game = chess.pgn.Game()
    node = game

    while not board.is_game_over():
        if board.turn:
            move = engine.play(board, chess.engine.Limit(nodes=5000)).move
        else:
            root = MonteCarloTreeSearchNode(state=board)
            best_child = root.best_action(session, sim_no=3200, temp=0.0)
            move = best_child.parent_action

        board.push(move)
        node = node.add_variation(move)

    pgn_filename = f"games/game_black_{game_num}.pgn"
    with open(pgn_filename, "w") as f:
        f.write(str(game))

    if board.result() == "0-1":
        Score += [1]
    elif board.result() == "1/2-1/2":
        Score += [0.5]
    else:
        Score += [0]

    print(f"Game {game_num} finished. Result: {board.result()} - saved to {pgn_filename}")

    
percent = float(sum(Score)/len(Score))
percent = max(0.001, min(0.999, percent))
del_R = 400*math.log10(percent/(1-percent))
model_elo = STOCKFISH_ELO + del_R

print("Model Percentage: ", percent)
print("Model ELO: ", model_elo)

engine.quit()
