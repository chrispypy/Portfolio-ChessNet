# ChessNet: AlphaZero-style Reinforcement Learning for Chess Endgames

ChessNet is an AlphaZero-style engine written from scratch in Python and TensorFlow/Keras. It learns to play chess endgames purely through self-play: a residual neural network guides a Monte Carlo Tree Search, and the games it plays against itself become its own training data. It uses no human games and no hand-crafted evaluation.

**Scope.** Training a full chess engine the AlphaZero way takes thousands of GPU hours. To make the approach work on a single consumer GPU, this project deliberately restricts itself to endgames with kings, queens and rooks, with **King + Queen vs. King + Rook (KQvKR)** as the final goal. KQvKR is tactically rich and asymmetric, and it is notoriously difficult to convert even for strong human players.

## Results

- The network learned to convert KQvK, KRvK and finally KQvKR from random positions, progressing through all four curriculum phases on its own.
- In the final KQvKR phase it converts **roughly 75–95 % of theoretically won positions**. "Won" is defined by the Syzygy tablebase; the network never sees the tablebase evaluation itself.
- Tested against Stockfish via a UCI wrapper, the trained network can hold its own in the KQvKR endgame.
- Total compute: about 200 hours on a single GPU and around 1.3 billion MCTS simulations, running at about 2,200 nodes per second.

![Win rate during training](docs/winrate.png)

*Share of theoretically won positions the network actually converted during self-play. The dotted lines mark the transitions between curriculum phases.*

![Policy and value loss](docs/losses.png)

## How it works

### Network

![Network architecture](docs/architecture.png)

- **Input:** the board encoded as an 8×8×6 tensor, with one plane each for the king, queen and rook of the side to move and of the opponent
- **Backbone:** a 3×3 convolution followed by 8 residual blocks with 128 filters each
- **Policy head:** 3,584 logits (64 squares × 56 queen-style move directions/distances), which covers every king, queen and rook move
- **Value head:** win/draw/loss probabilities

### Search

- **PUCT** selection, the same exploration/exploitation rule used by AlphaZero
- **Batched leaf evaluation** with virtual loss, so the GPU evaluates many positions per call
- **Dirichlet noise** at the root during self-play to keep exploration diverse

### Training and curriculum

Starting directly with KQvKR would produce mostly meaningless games, so training follows a curriculum:

| Phase | Endgame | Purpose |
|---|---|---|
| 1 | KQvK, short distance to mate | learn what checkmate is |
| 2 | KQvK, arbitrary positions | convert with the queen |
| 3 | KRvK (+ some KQvK) | the harder rook mate |
| 4 | KQvKR (+ some KRvK) | the target endgame |

The model moves on to the next phase once its win rate passes a threshold. Syzygy tablebases are used **only to generate meaningful starting positions** and to measure the win rate. The training targets come entirely from self-play. Board symmetries (flips and rotation) are used for data augmentation.

Each new model must beat the current best model in an automated evaluation match before it replaces it.

**Lesson learned:** most of the compute went into network inference inside the MCTS during self-play, not into gradient updates. A faster search, for example a compiled language or tree reuse between moves, would be the most effective next step.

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

In a second terminal, while `selfplay.py` is running:

```bash
python serve_viewer.py
```

Then open http://localhost:8080 to watch the current self-play games and the network's evaluation.

## Project structure

| File | Purpose |
|---|---|
| `chessnet.py` | network architecture (ResNet with policy and value heads) |
| `encoder.py` | board and move encoding, including symmetry augmentation |
| `mcts.py` | batched Monte Carlo Tree Search used for self-play |
| `selfplay.py` | training loop: curriculum, self-play, training, evaluation matches |
| `game_logger.py` | writes the current game for the live viewer |
| `app.py`, `gui_mcts.py`, `templates/` | interactive web app with MCTS visualization |
| `serve_viewer.py`, `viewer.html` | live viewer for the training process |
