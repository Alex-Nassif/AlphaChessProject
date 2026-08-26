import chess
import numpy as np

MOVE_PLANES = 73

DIRECTIONS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1)
]

KNIGHT_MOVES = [
    (2, 1), (1, 2), (-1, 2), (-2, 1),
    (-2, -1), (-1, -2), (1, -2), (2, -1)
]
def flip_if_black(board, r, c):
    if board.turn == chess.BLACK:
        return 7 - r, 7 - c
    return r, c


def unflip_if_black(board, r, c):
    if board.turn == chess.BLACK:
        return 7 - r, 7 - c
    return r, c

def move_to_plane(move: chess.Move, board: chess.Board):
    from_sq = move.from_square
    to_sq = move.to_square

    r, c = divmod(from_sq, 8)
    r2, c2 = divmod(to_sq, 8)

    r, c = flip_if_black(board, r, c)
    r2, c2 = flip_if_black(board, r2, c2)

    dr = r2 - r
    dc = c2 - c

    # promotion
    if move.promotion and move.promotion != chess.QUEEN:
        promo_map = {
            chess.KNIGHT: 0,
            chess.BISHOP: 1,
            chess.ROOK: 2
        }

        direction = (np.sign(dr), np.sign(dc))
        dir_map = {
            (1, -1): 0,
            (1, 0): 1,  
            (1, 1): 2  
        }
        plane = 64 + dir_map[direction] * 3 + promo_map[move.promotion]
        return r, c, plane

    # knight moves
    for k_idx, (kr, kc) in enumerate(KNIGHT_MOVES):
        if (dr, dc) == (kr, kc):
            return r, c, 56 + k_idx

    # queen moves
    for d_idx, (d_r, d_c) in enumerate(DIRECTIONS):
        for dist in range(1, 8):
            if dr == d_r * dist and dc == d_c * dist:
                plane = d_idx * 7 + (dist - 1)
                return r, c, plane


    raise ValueError(f"Move not encodable: {move}")

def plane_to_move(r, c, plane, board: chess.Board):
    r_orig, c_orig = r, c

    from_sq = r * 8 + c

    if plane < 56:
        d_idx = plane // 7
        dist = (plane % 7) + 1
        dr, dc = DIRECTIONS[d_idx]
        r2 = r + dr * dist
        c2 = c + dc * dist

    elif plane < 64:
        dr, dc = KNIGHT_MOVES[plane - 56]
        r2 = r + dr
        c2 = c + dc

    else:
        promo_idx = plane - 64
        dir_idx = promo_idx // 3
        piece_idx = promo_idx % 3

        dir_map = [
            (1, -1),
            (1, 0),
            (1, 1)
        ]
        promo_map = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

        dr, dc = dir_map[dir_idx]
        r2 = r + dr
        c2 = c + dc

        if not (0 <= r2 < 8 and 0 <= c2 < 8):
            raise ValueError("Out of bounds")

        # unflip
        r_u, c_u = unflip_if_black(board, r_orig, c_orig)
        r2_u, c2_u = unflip_if_black(board, r2, c2)

        return chess.Move(
            r_u * 8 + c_u,
            r2_u * 8 + c2_u,
            promotion=promo_map[piece_idx]
        )
    if not (0 <= r2 < 8 and 0 <= c2 < 8):
        raise ValueError("Out of bounds")

    r_u, c_u = unflip_if_black(board, r_orig, c_orig)
    r2_u, c2_u = unflip_if_black(board, r2, c2)

    final_from = r_u * 8 + c_u
    final_to = r2_u * 8 + c2_u

    # added in case of queen promotion
    piece = board.piece_at(final_from)
    if piece and piece.piece_type == chess.PAWN:
        if r2_u == 0 or r2_u == 7:
            return chess.Move(final_from, final_to, promotion=chess.QUEEN)

    return chess.Move(final_from, final_to)

def plane_to_index(r, c, plane):
    return r * 8 * 73 + c * 73 + plane
def index_to_plane(idx):
    r = idx // (8 * 73)
    rem = idx % (8 * 73)
    c = rem // 73
    plane = rem % 73
    return r, c, plane
def legal_move_mask(board: chess.Board):
    mask = np.zeros((8, 8, 73), dtype=np.float32)

    for move in board.legal_moves:
        try:
            r, c, p = move_to_plane(move, board)
            mask[r, c, p] = 1.0
        except:
            pass

    return mask
def move_to_index(move: chess.Move, board: chess.Board):
    r, c, p = move_to_plane(move, board)
    return plane_to_index(r, c, p)

def index_to_move(idx, board: chess.Board):
    r, c, p = index_to_plane(idx)
    return plane_to_move(r, c, p, board)

if __name__ == "__main__":
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    board.push_san("Nf3")
    mask = legal_move_mask(board)
    print("Legal moves:", int(mask.sum()))