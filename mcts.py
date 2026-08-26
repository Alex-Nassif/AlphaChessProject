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
import onnxruntime as ort
import multiprocessing as mp
import random
from alphaZeroEncoding import plane_to_index, move_to_index


#inspired by https://ai-boson.github.io/mcts/
class MonteCarloTreeSearchNode():
    def __init__(self, state=None, parent=None, parent_action=None, P=0):
        self.state = state
        self.parent = parent
        self.children = []
        self._number_of_visits = 0
        self.P = P      # prior prob
        self.Q = 0      # mean value
        self.parent_action = parent_action
        return



    def n(self):
        return self._number_of_visits


    def expand(self, session):
        board = board_to_tensor(self.state)
        tensor = np.expand_dims(board, axis=0)
        policy, value = session.run(None, {'input': tensor})
        policy = F.softmax(torch.from_numpy(policy[0]), dim=0).numpy()
        value = value[0][0].item()
        self._create_children(policy)
        return value

    def _create_children(self, policy):
        if self.children:
            return
        for move in self.state.legal_moves:
            idx = move_to_index(move=move, board=self.state)
            p = policy[idx] if idx != -1 else 1e-6
            child_board = self.state.copy()
            child_board.push(move)
            child_node = MonteCarloTreeSearchNode(child_board, parent=self, parent_action=move, P=p)
            self.children.append(child_node)

    def _select_leaf(self):
        current = self
        while current.children:
            current = current.best_child()
        return current
    
    def is_terminal_node(self):
        return self.state.is_game_over()
    
    
    def backpropagate(self, reward):
        self._number_of_visits += 1.

        self.Q = ((self.n() - 1)*self.Q + reward)/self.n()

        if self.parent:
            # flip reward for parent, since parent is on the other team
            self.parent.backpropagate(-reward)


    def best_child(self, c_param=0.1):

        U = []


        for child in self.children:

            Na = np.sqrt(max(self.n(), 1))

            # switched to -child.Q, since we are doing relative now
            # a high child.Q means the move is good for our opponent
            PUCT = -child.Q + c_param*child.P* Na / (1 + child.n())
            U.append(PUCT)

        return self.children[np.argmax(U)]



    def _tree_policy(self, session):

        current_node = self


        while current_node.children:
            current_node = current_node.best_child()
        if current_node.is_terminal_node():
            return current_node.game_result(), current_node
        value = current_node.expand(session)
        return value, current_node

    def best_action(self, session, sim_no=40, temp=0, batch_size=16):

        if not self.children:
            self.expand(session)

        alpha = 0.3
        epsilon = 0.25
        noise = np.random.dirichlet([alpha] * len(self.children))
        for i, child in enumerate(self.children):
            child.P = (1 - epsilon) * child.P + epsilon * noise[i]

        sims_left = sim_no - 1
        while sims_left > 0:
            batch = min(batch_size, sims_left)
            leaves = [self._select_leaf() for _ in range(batch)]

            non_term = [(i, l) for i, l in enumerate(leaves) if not l.is_terminal_node()]
            values = [l.game_result() if l.is_terminal_node() else None for l in leaves]

            if non_term:
                idxs, nt_leaves = zip(*non_term)
                tensors = np.stack([board_to_tensor(l.state) for l in nt_leaves])
                policies, vals = session.run(None, {'input': tensors})
                for j, (i, leaf) in enumerate(zip(idxs, nt_leaves)):
                    policy = F.softmax(torch.from_numpy(policies[j]), dim=0).numpy()
                    leaf._create_children(policy)
                    values[i] = vals[j][0].item()

            for leaf, val in zip(leaves, values):
                leaf.backpropagate(val)
            sims_left -= batch

        N = np.array([child.n() for child in self.children])
        if temp == 0:
            P = np.zeros_like(N, dtype=float)
            P[np.argmax(N)] = 1.0
        else:
            Na = N ** (1.0 / temp)
            P = Na / np.sum(Na)

        return self.children[np.random.choice(len(self.children), p=P)]



    def is_game_over(self):
        '''
        Modify according to your game or 
        needs. It is the game over condition
        and depends on your game. Returns
        true or false
        '''
        return self.state.is_game_over()

    def game_result(self):
        '''
        Modify according to your game or 
        needs. Returns 1 or 0 or -1 depending
        on your state corresponding to win,
        tie or a loss.
        '''
        if self.state.result() == "1/2-1/2":
            return 0
        

        if self.state.result() == "1-0":
            return 1 if self.state.turn == chess.WHITE else -1
        elif self.state.result() == "0-1":
            return 1 if self.state.turn == chess.BLACK else -1
        
        return 0

def train_model_rl(model) -> None:


    path_names = glob.glob("reinforcement_learning/gen1/game_*.pt")

    data = []
    for path in path_names:
        game = torch.load(path, weights_only=False)
        data.extend(game)

    pos, pol, vals = zip(*data)

    tensor_positions = torch.stack([torch.as_tensor(p).float() for p in pos])
    tensor_moves = torch.stack([torch.as_tensor(p).float() for p in pol])
    tensor_values = torch.tensor(vals).float().view(-1, 1)

    dataset = ChessDataset(tensor_positions, tensor_moves, tensor_values)

    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on :", device)


    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    loss_fn = torch.nn.CrossEntropyLoss()
    loss_val = torch.nn.MSELoss()
    VALUE_PARAM = 1.0

    EPOCHS = 2

    scaler = torch.amp.GradScaler()
    for epoch in range(EPOCHS):

        total_loss = 0
        total_loss_p = 0
        total_loss_v = 0

        for x,y,v in tqdm(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            v = v.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
                pred = model(x)
                loss_p = loss_fn(pred["policy"], y)
                loss_v = loss_val(pred["value"], v)
                loss = loss_p + VALUE_PARAM*loss_v


            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()


            total_loss += loss.item()
            total_loss_p += loss_p.item()
            total_loss_v += loss_v.item()

        avg_total = total_loss / len(loader)
        avg_p = total_loss_p / len(loader)
        avg_v = total_loss_v / len(loader)
        print(f"Epoch {epoch} | Total: {avg_total:.4f} | Policy: {avg_p:.4f} | Value: {avg_v:.4f}")

    torch.save(model.state_dict(),"rl_models/gen1_model.pth")

    print("Model saved")

class ChessDataset(Dataset):

    def __init__(self, positions, moves, values):
        self.positions = positions
        self.moves = moves
        self.values = values

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return self.positions[idx], self.moves[idx], self.values[idx]


# Plays games and stores outcomes for training
def play_game(game_id):

    
    session = ort.InferenceSession("models/chess_model.onnx", providers=['CUDAExecutionProvider', 'ROCMExecutionProvider', 'CPUExecutionProvider'])

    board = chess.Board()
    game = chess.pgn.Game()
    node = game


    data = []
    while not board.is_game_over():
        root = MonteCarloTreeSearchNode(state=board)
        best_child = root.best_action(session, temp=0.3)

        current_board_tensor = board_to_tensor(board)

        FEATURE_SPACE = 73*8*8
        policy = np.zeros(FEATURE_SPACE)
        total_visits = root.n()

        for child in root.children:
            # move_san = board.san(child.parent_action)
            # idx = move_to_idx.get(move_san, -1)
            idx = move_to_index(move=child.parent_action, board=board)
            policy[idx] = child.n()/total_visits

        data.append((current_board_tensor, policy, board.turn))

        move = best_child.parent_action

        board.push(move)
        node = node.add_variation(move)

    result = board.result()
    final = []

    for positions, policy, turn in data:
        value = 0.0
        if result == "1-0":
            value = 1.0 if turn == chess.WHITE else -1.0
        elif result == "0-1":
            value = 1.0 if turn == chess.BLACK else -1.0
        final.append((positions, policy, value))
        
    
    torch.save(final, f"reinforcement_learning/gen1/game_{game_id}.pt")
    print(f"Game {game_id} finished. Result: {board.result()}")


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Train chess model using RL"
    )
    parser.add_argument("--numgames", type=int, default="100", help="number of games to make and train on")
    # parser.add_argument("--overwrite", action="store_true", help="Load tensors from processed_data/ . Use --overwrite to overwrite")
    parser.add_argument("--numcores", type=int, default="10", help="number of cpu cores to play on")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on :", device)

    mp.set_start_method('spawn', force=True)
    game_id=range(args.numgames)

    print(f"Playing {args.numgames} games")
    with mp.Pool(processes=args.numcores) as pool:
        pool.map(play_game,game_id)


    model = ChessNet().to(device)
    state_dict = torch.load("models/chess_model.pth", weights_only=True)
    model.load_state_dict(state_dict=state_dict)
    model.train() # switch back to training
    train_model_rl(model=model)
