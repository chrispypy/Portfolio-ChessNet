# ChessNet: AlphaZero-style Reinforcement Learning for Chess Endgames

ChessNet is an AlphaZero-style engine written from scratch in Python and TensorFlow/Keras. It learns to play chess endgames purely through self-play: a residual neural network guides a Monte Carlo Tree Search, and the games it plays against itself become its own training data. It uses no human games and no hand-crafted evaluation.

**Scope.** Training a full chess engine the AlphaZero way takes thousands of GPU hours. To make the approach work on a single consumer GPU, this project deliberately restricts itself to endgames with kings, queens and rooks, with **King + Queen vs. King + Rook (KQvKR)** as the final goal. KQvKR is tactically rich and asymmetric, and it is notoriously difficult to convert even for strong human players.

## Results

- The network learned to convert KQvK, KRvK and finally KQvKR from random positions, progressing through all four curriculum phases on its own.
- In the final KQvKR phase it converts **roughly 75–95 % of theoretically won positions in self-play**, i.e. against its own defense. "Won" is defined by the Syzygy tablebase; the network never sees the tablebase evaluation itself.
- **Against Stockfish the picture is different.** In a benchmark of 11 games (2,000 simulations per move, Stockfish 0.1 s per move) the network won 7, all of them within 23 plies. The 4 draws all came from the 50-move rule: the network kept the theoretical win but made no progress against Stockfish's defense.
- Total compute: about 200 hours on a single GPU and around 1.3 billion MCTS simulations, running at about 2,200 nodes per second.

### What the Stockfish benchmark revealed

Won KQvKR positions fall into two groups: about a third are decided by an immediate tactic (the rook falls within 4 plies), while about half need more than 30 plies of technique to separate the rook from its king. The first version of the network handled the tactics but not the technique. Three causes:

1. **Weak sparring partner.** In self-play the network also defends the rook side, and it does so poorly. The attacking side therefore never learned to beat a defense that keeps king and rook together, which is exactly what Stockfish does.
2. **No sense of time.** The input contained only the pieces, so the network could not see the 50-move counter or repeated positions.
3. **Too much reuse of training data.** Up to 30 epochs per iteration meant every position was trained on about 40 times before leaving the replay buffer.

A second training run addresses these points (see *Training* below) and is in progress. The win-rate plot below shows the first run.

![Win rate during training](docs/winrate.png)

*Share of theoretically won positions the network actually converted during self-play. The dotted lines mark the transitions between curriculum phases.*

![Policy and value loss](docs/losses.png)

## How it works

### Network

![Network architecture](docs/architecture.png)

- **Input:** an 8×8×8 tensor: one plane each for the king, queen and rook of the side to move and of the opponent, plus the 50-move counter and a repetition flag. The two extra planes were added to the trained 6-plane network with zero-initialised weights (`migrate_checkpoint.py`), so training could continue without starting over.
- **Backbone:** a 3×3 convolution followed by 8 residual blocks with 128 filters each
- **Policy head:** 3,584 logits (64 squares × 56 queen-style move directions/distances), which covers every king, queen and rook move
- **Value head:** win/draw/loss probabilities

### Search

- **PUCT** selection, the same exploration/exploitation rule used by AlphaZero
- **Batched leaf evaluation** with virtual loss, so the GPU evaluates many positions per call
- **Dirichlet noise** at the root during self-play to keep exploration diverse
- **Tree reuse:** the subtree below the move that was played becomes the next root, which saves about 30 % of network evaluations. Noise only ever lives on the current root, so a reused subtree has clean priors and simply receives fresh noise.

### Training and curriculum

Starting directly with KQvKR would produce mostly meaningless games, so training follows a curriculum:

| Phase | Endgame | Purpose |
|---|---|---|
| 1 | KQvK, short distance to mate | learn what checkmate is |
| 2 | KQvK, arbitrary positions | convert with the queen |
| 3 | KRvK (+ some KQvK) | the harder rook mate |
| 4 | KQvKR (+ some KRvK) | the target endgame |

The model moves on to the next phase once its win rate passes a threshold. Board symmetries (flips and rotation) are used for data augmentation, and every 20 iterations the current model plays an evaluation match against the best one so far.

**Training stays tabula rasa.** Syzygy tablebases are used only to pick starting positions and to *measure* progress; all training targets come from self-play. Since the second run:

- **The defending side searches deeper** (twice as many simulations), so the network faces a stronger version of itself instead of an external expert.
- **Evaluation games against perfect tablebase defense** make up 10 % of KQvKR games. They only measure the win rate (`win_rate_vs_tb`) and are never added to the replay buffer. They use positions where the rook cannot be won within 10 plies, so quick tactics do not inflate the number.
- **4 epochs per iteration** instead of up to 30.

**Lesson learned:** most of the compute went into network inference inside the MCTS during self-play, not into gradient updates. Tree reuse is now implemented; a compiled search would be the next step.

## Usage

```bash
pip install -r requirements.txt
```

The 3- and 4-piece Syzygy tables needed for training are included in `syzygy/`.

### Play against the trained model

```bash
python app.py
```

Then open http://localhost:5000. The web interface shows the board together with live MCTS statistics such as visit counts, move evaluations and the win probability. Only positions with kings, queens and rooks are supported.

### Train from scratch

```bash
python selfplay.py
```

Checkpoints are written to `checkpoints/`. To start completely from scratch, remove or rename `checkpoints/model_best.keras` first. Otherwise every new model is benchmarked against the provided trained one and will not be accepted for a long time.

### Watch training live

In a second terminal, while `selfplay.py` or the benchmark is running:

```bash
python serve_viewer.py          # optional: a different port, e.g. python serve_viewer.py 8081
```

Then open http://localhost:8080/viewer.html to watch the current games and the network's evaluation.

### Benchmark against Stockfish

```bash
python benchmark_stockfish.py --games 50 --sims 2000
```

The network plays the queen side from random positions that the tablebase rates as won and in which the rook cannot be won within 10 plies (`--min-dtz`); Stockfish defends. The script reports the win rate with a 95 % confidence interval and stores every game in a JSON file. Requires a `stockfish` binary in `PATH`.

## Project structure

| File | Purpose |
|---|---|
| `chessnet.py` | network architecture (ResNet with policy and value heads) |
| `encoder.py` | board and move encoding, including symmetry augmentation |
| `mcts.py` | batched Monte Carlo Tree Search used for self-play |
| `selfplay.py` | training loop: curriculum, self-play, training, evaluation matches |
| `benchmark_stockfish.py` | benchmark against Stockfish with confidence interval |
| `migrate_checkpoint.py` | carries a trained 6-plane model over to the 8-plane input |
| `game_logger.py` | writes the current game for the live viewer |
| `app.py`, `gui_mcts.py`, `templates/` | interactive web app with MCTS visualization |
| `serve_viewer.py`, `viewer.html` | live viewer for the training process |
