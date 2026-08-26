import pandas as pd
import chess
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pickle
import numpy as np
import argparse

from model_utils import ChessNet, board_to_tensor
from alphaZeroEncoding import plane_to_index, move_to_index


class ChessDataset(Dataset):

    def __init__(self, positions, moves, values):
        self.positions = positions
        self.moves = moves
        self.values = values

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):

        # board = chess.Board(self.positions[idx])

        # x = board_to_tensor(board)

        # y = move_to_idx[self.moves[idx]]

        return self.positions[idx], self.moves[idx], self.values[idx]
    
def train_model(data_path: str, overwrite_tensors: bool) -> None:
    
    NUM_ITERS = 10
    if overwrite_tensors:
        CHUNK_SIZE = 20000


        for i, df in enumerate(pd.read_csv(data_path, chunksize=CHUNK_SIZE)):

            if i >= NUM_ITERS:
                break

            print("="*40)
            print("WRITING TO TENSORS")
            print("="*40)
            positions = []
            moves = []
            values = []


            for game_moves in tqdm(zip(df["moves"], df["winner"])):

                moves_str, winners_str = game_moves

                board = chess.Board()

                if winners_str == "white":
                    value = float(1.0)
                elif winners_str == "black":
                    value = float(-1.0)
                else:
                    value = float(0.0)

                for move in moves_str.split():

                    move_obj = board.parse_san(move)
                    tensor = board_to_tensor(board)
                    positions.append(tensor)
                    moves.append(move_to_index(move=move_obj, board=board))

                    # convert to turn-blind value
                    # now 1 means we (player whose turn it is) won
                    turn_multiplier = 1 if board.turn == chess.WHITE else -1
                    values.append(value * turn_multiplier)


                    try:
                        board.push_san(move)
                    except:
                        break

            tensor_positions = torch.tensor(np.stack(positions, axis=0)).float()
            tensor_moves = torch.tensor(moves).long()
            tensor_values = torch.tensor(values).float().view(-1, 1)
                

            torch.save(tensor_positions,f"processed_data/positions_{i}.pt")
            torch.save(tensor_moves,f"processed_data/moves_{i}.pt")
            torch.save(tensor_values,f"processed_data/values_{i}.pt")
            print("="*40)
            print("SAVED TENSORS")
            print("="*40)




    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on :", device)

    model = ChessNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    loss_val = torch.nn.MSELoss()
    scaler = torch.amp.GradScaler()
    VALUE_PARAM = 0.5

    EPOCHS = 5


    for epoch in range(EPOCHS):
        print("="*40)
        print(f"STARTING EPOCH {epoch}")
        print("="*40)

        if epoch == 2:
            VALUE_PARAM = 2.0
            for param in optimizer.param_groups:
                param['lr'] = 1e-4

        for i in range(NUM_ITERS):
            print("="*40)
            print(f"STARTING ITER {i}")
            print("="*40)
            tensor_positions = torch.load(f"processed_data/positions_{i}.pt", weights_only=True)
            tensor_moves = torch.load(f"processed_data/moves_{i}.pt", weights_only=True)
            tensor_values = torch.load(f"processed_data/values_{i}.pt", weights_only=True)

            dataset = ChessDataset(tensor_positions, tensor_moves, tensor_values)

            loader = DataLoader(dataset, batch_size=1024, shuffle=True, num_workers=4, pin_memory=True)

            total_loss = 0
            total_loss_p = 0
            total_loss_v = 0

            for x,y,v in tqdm(loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                v = v.to(device, non_blocking=True)

                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    pred = model(x)
                    loss_p = loss_fn(pred["policy"], y)
                    loss_v = loss_val(pred["value"], v)
                    loss = loss_p + VALUE_PARAM*loss_v

                # pred = model(x)

                # loss = loss_fn(pred,y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer=optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #prevent gradient spikes
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                # loss.backward()

                # optimizer.step()



                total_loss += loss.item()
                total_loss_p += loss_p.item()
                total_loss_v += loss_v.item()

            # save_list = [3, 12, 16]

            # if epoch in save_list: 
            #     torch.save(model.state_dict(),"models/chess_model_epoch_"+ str(epoch) +".pth")
            #     print("="*40)
            #     print("SAVED MODEL")
            #     print("="*40)

            avg_total = total_loss / len(loader)
            avg_p = total_loss_p / len(loader)
            avg_v = total_loss_v / len(loader)
            print(f"Epoch {epoch} | Total: {avg_total:.4f} | Policy: {avg_p:.4f} | Value: {avg_v:.4f}")
            del tensor_positions, tensor_moves, tensor_values, dataset, loader

        if epoch != EPOCHS - 1:
            torch.save(model.state_dict(),f"models/chess_model_epoch_{epoch}.pth")


    torch.save(model.state_dict(),"models/chess_model.pth")

    print("Model saved")


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Train chess model"
    )
    parser.add_argument("--path", type=str, default="hf_games.csv", help="Path for training data")
    parser.add_argument("--overwrite", action="store_true", help="Load tensors from processed_data/ . Use --overwrite to overwrite")
    args = parser.parse_args()

    train_model(args.path, args.overwrite)

