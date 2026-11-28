"""
Überträgt ein trainiertes Modell mit 6 Eingabe-Ebenen auf die neue Eingabe mit
N_PLANES Ebenen (zusätzlich 50-Züge-Zähler und Wiederholungs-Flag).

Alle Gewichte werden übernommen; die erste Faltungsschicht bekommt für die neuen
Ebenen Gewichte mit dem Wert null. Das migrierte Netz verhält sich dadurch zunächst
exakt wie das alte und lernt die neuen Informationen im weiteren Training dazu.

Usage:
    python migrate_checkpoint.py
"""

import os
import shutil

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import chess
import keras
import numpy as np

from chessnet import build_chessnet
from encoder import BoardEncoder, N_PLANES

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
BACKUP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints_backup_6planes')
MODEL_FILES = ['model_best.keras', 'model_latest.keras']


def migrate(old_model: keras.Model) -> keras.Model:
    new_model = build_chessnet()
    old_layers = [l for l in old_model.layers if l.get_weights()]
    new_layers = [l for l in new_model.layers if l.get_weights()]
    assert len(old_layers) == len(new_layers), "Architektur passt nicht zusammen"

    for i, (old, new) in enumerate(zip(old_layers, new_layers)):
        weights = old.get_weights()
        if i == 0:  # erste Faltung: Kernel (3, 3, 6, F) -> (3, 3, N_PLANES, F)
            kernel = weights[0]
            padded = np.zeros(kernel.shape[:2] + (N_PLANES,) + kernel.shape[3:], dtype=kernel.dtype)
            padded[:, :, :kernel.shape[2], :] = kernel
            weights = [padded] + weights[1:]
        new.set_weights(weights)
    return new_model


def check_identical(old_model, new_model, n_positions=200):
    """Altes und neues Netz müssen auf zufälligen Stellungen dieselben Ausgaben liefern."""
    from selfplay import generate_random_endgame
    encoder = BoardEncoder()
    boards = [generate_random_endgame(endgame_dict={'KQvKR': 1.0})[0] for _ in range(n_positions)]
    new_in = np.stack([encoder.encode(b) for b in boards])
    old_in = new_in[:, :, :, :6]
    # Für den Vergleich die neuen Ebenen auf typische Werte setzen: sie dürfen nichts ändern
    new_in[:, :, :, 6] = 0.37
    new_in[:, :, :, 7] = 1.0
    old_out = old_model.predict(old_in, verbose=0)
    new_out = new_model.predict(new_in, verbose=0)
    max_diff = max(float(np.abs(o - n).max()) for o, n in zip(old_out, new_out))
    # Kleine Abweichungen (~1e-5) sind Rundungsrauschen der GPU
    assert max_diff < 1e-4, f"Abweichung zu groß: {max_diff}"
    return max_diff


def main():
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for name in MODEL_FILES:
        path = os.path.join(CHECKPOINT_DIR, name)
        if not os.path.exists(path):
            continue
        old_model = keras.models.load_model(path)
        if old_model.input_shape[-1] == N_PLANES:
            print(f"{name}: hat bereits {N_PLANES} Ebenen, nichts zu tun")
            continue
        backup = os.path.join(BACKUP_DIR, name)
        if not os.path.exists(backup):
            shutil.copy2(path, backup)
        new_model = migrate(old_model)
        max_diff = check_identical(old_model, new_model)
        new_model.save(path)
        print(f"{name}: migriert ({old_model.input_shape[-1]} -> {N_PLANES} Ebenen), "
              f"max. Abweichung {max_diff:.1e}; Original in {BACKUP_DIR}")


if __name__ == '__main__':
    main()
