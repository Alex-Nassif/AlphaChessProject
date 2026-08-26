import numpy as np
import pandas as pd
import chess
import chess.pgn
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
from model_utils import ChessNet, board_to_tensor
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import glob


if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on :", device)
    model = ChessNet().to(device)
    state_dict = torch.load("models/chess_model.pth", weights_only=True)
    model.load_state_dict(state_dict=state_dict)
    model.eval()

    sample_board = chess.Board()
    sample = torch.from_numpy(board_to_tensor(sample_board)).float()
    sample_input = sample.unsqueeze(0).to(device)

    torch.onnx.export(model, sample_input,"models/chess_model.onnx", input_names=['input'], output_names=['policy', 'value'],
                      dynamic_axes= { 'input': {0: 'batch_size'}, 'policy': {0: 'batch_size'}, 'value': {0: 'batch_size'}})
    
    print("Model exported")