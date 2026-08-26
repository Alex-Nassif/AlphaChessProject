import numpy as np
import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

piece_map = {
    chess.PAWN:0,
    chess.KNIGHT:1,
    chess.BISHOP:2,
    chess.ROOK:3,
    chess.QUEEN:4,
    chess.KING:5
}

def board_to_tensor(board):

    tensor = np.zeros((19,8,8), dtype=np.float32)
    #https://medium.com/@tushar.thanvi2005/neuro-tree-building-a-chess-engine-with-cnn-and-mcts-e9b838be4997
    #0-5 white pieces
    #6-11 black pieces
    #12-15 castling rights (white KS, white QS, black KS, black QS)
    #16 en passant
    #17 move count
    #18 turn

    # made some changes such that it always looks like we are the one playing
    # i.e. the bottom of the board is the player, no matter if white or black
    # therefore, we are only playing with 'relative' colors

    if board.turn==chess.WHITE:
        for square, piece in board.piece_map().items():

            row = square // 8
            col = square % 8

            offset = 0 if piece.color else 6
            idx = piece_map[piece.piece_type] + offset

            tensor[idx][row][col] = 1
    else:       #MIRROR FOR BLACK
        for square, piece in board.piece_map().items():

            row = 7 - (square // 8)
            col = 7 - (square % 8)

            offset = 6 if piece.color else 0
            idx = piece_map[piece.piece_type] + offset

            tensor[idx][row][col] = 1
    
    #castling
    if board.turn==chess.WHITE:
        tensor[12, :, :] = int(board.has_kingside_castling_rights(chess.WHITE))
        tensor[13, :, :] = int(board.has_queenside_castling_rights(chess.WHITE))
        tensor[14, :, :] = int(board.has_kingside_castling_rights(chess.BLACK))
        tensor[15, :, :] = int(board.has_queenside_castling_rights(chess.BLACK))
    else:
        tensor[12, :, :] = int(board.has_kingside_castling_rights(chess.BLACK))
        tensor[13, :, :] = int(board.has_queenside_castling_rights(chess.BLACK))
        tensor[14, :, :] = int(board.has_kingside_castling_rights(chess.WHITE))
        tensor[15, :, :] = int(board.has_queenside_castling_rights(chess.WHITE))

    #en pessant
    if board.ep_square is not None:
        ep_row, ep_col = divmod(board.ep_square, 8)
        if board.turn==chess.BLACK:
            ep_row = 7 - ep_row
            ep_col = 7 - ep_col
            
        tensor[16, ep_row, ep_col] = 1

    #move count (for 50 move rule)
    tensor[17, :, :] = board.halfmove_clock / 100

    #for three-fold repetition draw rule
    tensor[18, :, :] = int(board.is_repetition(2))
    return tensor

class ResidualBlock(nn.Module):
    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=channels,out_channels=channels,kernel_size=3,padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(in_channels=channels,out_channels=channels,kernel_size=3,padding=1)
        self.bn2 = nn.BatchNorm2d(channels)


    def forward(self,x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual #add our output to residual BEFORE relu
        return F.relu(out)


class ChessNet(nn.Module):

    def __init__(self):

        super().__init__()


        self.stem_conv = nn.Sequential(
            nn.Conv2d(19,128,3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.res_conv = nn.Sequential(
            ResidualBlock(128),
            ResidualBlock(128),   
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),
            ResidualBlock(128),   
            ResidualBlock(128),
            ResidualBlock(128),   
            ResidualBlock(128),
            ResidualBlock(128)
        )

        self.policy = nn.Sequential(
            nn.Conv2d(128,73,1,padding=0),
            nn.Flatten() # 73*8*8 is size of feature space in new alpha encoding
        )

        self.value = nn.Sequential(
            nn.Conv2d(128, 1, 1, padding=0),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1*8*8, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh()
        )

    def forward(self,x):

        x = self.stem_conv(x)
        x = self.res_conv(x)

        # x = x.view(x.size(0), -1)
        return {"policy": self.policy(x), "value": self.value(x)}
    
