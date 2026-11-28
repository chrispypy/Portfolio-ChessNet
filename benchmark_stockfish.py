"""
Benchmark gegen Stockfish im Endspiel KQvKR.

Das Netz spielt die Dame-Seite aus zufälligen Stellungen, die laut Syzygy-Tablebase
gewonnen sind; Stockfish verteidigt mit dem Turm. Gemessen wird, wie viele dieser
theoretisch gewonnenen Stellungen das Netz tatsächlich gewinnt.

Usage:
    python benchmark_stockfish.py --games 100
    python benchmark_stockfish.py --games 100 --sf-syzygy   # Stockfish verteidigt perfekt

Live zuschauen: in einem zweiten Terminal `python serve_viewer.py` starten und
http://localhost:8080 öffnen.
"""

import argparse
import json
import math
import os
import shutil
import time

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import chess
import chess.engine
import chess.syzygy
import keras
import numpy as np

from encoder import Encoder, BoardEncoder
from game_logger import GameLogger
from mcts import MCTS
from selfplay import SYZYGY_PATH, CHECKPOINT_DIR, won_kqvkr_position

MAX_PLIES = 400


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95-%-Konfidenzintervall für eine Gewinnrate (Wilson-Score-Intervall)."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def play_game(mcts: MCTS, engine, board: chess.Board, net_color: bool,
              simulations: int, sf_limit: chess.engine.Limit, logger: GameLogger,
              claim_draw: bool = True) -> dict:
    start_fen = board.fen()
    logger.new_game(board)
    eval_white = None
    while not board.is_game_over(claim_draw=claim_draw) and board.ply() < MAX_PLIES:
        if board.turn == net_color:
            visits, moves, root_eval = mcts.search(board, simulations, early_stopping=True, add_noise=False)
            move = moves[int(np.argmax(visits))]
            eval_white = root_eval if board.turn == chess.WHITE else -root_eval
        else:
            move = engine.play(board, sf_limit).move
        board.push(move)
        logger.log_move(board, move, eval_score=eval_white)
    finished = board.is_game_over(claim_draw=claim_draw)
    logger.game_over(board, board.result(claim_draw=claim_draw) if finished else '1/2-1/2')

    outcome = board.outcome(claim_draw=claim_draw)
    if outcome is not None and outcome.winner == net_color:
        result = 'win'
    elif outcome is not None and outcome.winner == (not net_color):
        result = 'loss'
    else:
        result = 'draw'
    return {
        'start_fen': start_fen,
        'result': result,
        'reason': outcome.termination.name if outcome else 'MAX_PLIES',
        'plies': len(board.move_stack),
        'moves': [m.uci() for m in board.move_stack],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--sims', type=int, default=400, help='MCTS-Simulationen pro Zug des Netzes')
    parser.add_argument('--sf-time', type=float, default=0.1, help='Bedenkzeit von Stockfish pro Zug in Sekunden')
    parser.add_argument('--sf-syzygy', action='store_true', help='Stockfish nutzt ebenfalls die Tablebases')
    parser.add_argument('--stockfish', default=shutil.which('stockfish') or 'stockfish')
    parser.add_argument('--no-claim-draw', action='store_true',
                        help='Dreifache Wiederholung und 50-Züge-Regel nicht als Remis werten '
                             '(nur die automatischen Regeln: fünffache Wiederholung, 75 Züge)')
    parser.add_argument('--min-dtz', type=int, default=10,
                        help='nur Stellungen, in denen der Turm erst nach mehr als N Halbzügen '
                             'fällt (0 = alle gewonnenen Stellungen, auch triviale Taktiken)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='benchmark_results.json')
    args = parser.parse_args()

    np.random.seed(args.seed)
    model = keras.models.load_model(os.path.join(CHECKPOINT_DIR, 'model_best.keras'))
    mcts = MCTS(model, Encoder(), BoardEncoder())
    tablebase = chess.syzygy.open_tablebase(SYZYGY_PATH)

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    if args.sf_syzygy:
        engine.configure({'SyzygyPath': os.path.abspath(SYZYGY_PATH)})
    sf_limit = chess.engine.Limit(time=args.sf_time)

    logger = GameLogger(write_every=1)
    games = []
    start = time.time()
    try:
        for i in range(args.games):
            board, net_color, dtz = won_kqvkr_position(tablebase, args.min_dtz)
            game = play_game(mcts, engine, board, net_color, args.sims, sf_limit, logger,
                             claim_draw=not args.no_claim_draw)
            game['start_dtz'] = dtz
            games.append(game)
            wins = sum(g['result'] == 'win' for g in games)
            print(f"Partie {i + 1:3d}/{args.games}: {game['result']:4s} "
                  f"({game['reason']}, {game['plies']} Halbzüge) | "
                  f"bisher {wins}/{len(games)} gewonnen", flush=True)
    finally:
        engine.quit()

    n = len(games)
    wins = sum(g['result'] == 'win' for g in games)
    draws = sum(g['result'] == 'draw' for g in games)
    low, high = wilson_interval(wins, n)
    summary = {
        'games': n, 'wins': wins, 'draws': draws, 'losses': n - wins - draws,
        'win_rate': wins / n if n else 0.0,
        'win_rate_ci95': [round(low, 3), round(high, 3)],
        'settings': {'mcts_simulations': args.sims, 'stockfish_time_s': args.sf_time,
                     'stockfish_syzygy': args.sf_syzygy, 'claim_draw': not args.no_claim_draw,
                     'min_dtz': args.min_dtz,
                     'seed': args.seed},
        'duration_min': round((time.time() - start) / 60, 1),
    }
    with open(args.out, 'w') as f:
        json.dump({'summary': summary, 'games': games}, f, indent=2)

    print(f"\nGewonnen: {wins}/{n} = {summary['win_rate']:.1%} "
          f"(95-%-Konfidenzintervall: {low:.1%} – {high:.1%})")
    print(f"Remis: {draws}, verloren: {summary['losses']} | Ergebnisse in {args.out}")


if __name__ == '__main__':
    main()
