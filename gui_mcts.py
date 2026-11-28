import chess
import cython_chess
import numpy as np
import tensorflow as tf

from encoder import N_PLANES
import time

C_PUCT = 1.5
VIRTUAL_LOSS = 3.0
BATCH_SIZE = 16

class MCTSNode:
    def __init__(self, board: chess.Board = None, parent=None, move=None, parent_action_idx=None):
        self.board = board
        self.parent = parent
        self.move = move
        self.parent_action_idx = parent_action_idx
        
        self.children: dict[chess.Move, 'MCTSNode'] = {}
        self.legal_moves = []
        self.child_priors = np.array([], dtype=np.float32)
        self.child_visits = np.array([], dtype=np.float32)
        
        self.visit_count = 0.0
        self.value_sum = 0.0
        self.prior = 0.0
        
        self.is_terminal_win = False
        self.fatal_moves = set()
        
        if self.board is not None:
            self._init_board_state()
        else:
            self.is_terminal = False
            self.terminal_value = None

    def is_repetition(self):
        """Prüft auf Wiederholungen im MCTS-Baum UND in der GUI-Historie."""
        if self.board is None:
            return False
        curr_key = self.board._transposition_key()
        node = self.parent
        while node is not None:
            if node.board is not None and node.board._transposition_key() == curr_key:
                return True
            if hasattr(node, "history_set") and curr_key in node.history_set:
                return True
            node = node.parent
        return False

    def _init_board_state(self):
        self.legal_moves = list(cython_chess.generate_legal_moves(self.board, chess.BB_ALL, chess.BB_ALL))
        
        is_rep = self.is_repetition()
            
        # ── KLARE TERMINAL-LOGIK (inklusive Insufficient Material) ──
        if is_rep or (self.board.halfmove_clock >= 100) or self.board.is_insufficient_material():
            # Remis durch Wiederholung, 50-Züge-Regel ODER zu wenig Material (z.B. KvK)
            self.is_terminal = True
            self.terminal_value = 0.0
            
        elif len(self.legal_moves) == 0:
            # Keine legalen Züge mehr
            self.is_terminal = True
            if self.board.is_check():
                self.terminal_value = -1.0  # Echtes Matt
                if self.parent is not None:
                    self.parent.is_terminal_win = True
                    if self.parent.parent is not None:
                        self.parent.parent.fatal_moves.add(self.parent.move)
            else:
                self.terminal_value = 0.0  # Patt
                
        else:
            # Normales Spiel geht weiter
            self.is_terminal = False
            self.terminal_value = None

    def ensure_board(self):
        if self.board is None:
            self.board = self.parent.board.copy()
            self.board.push(self.move)
            self._init_board_state()

    def update_stats(self, visit_delta, value_delta):
        self.visit_count += visit_delta
        self.value_sum += value_delta
        if self.parent is not None and self.parent_action_idx is not None:
            self.parent.child_visits[self.parent_action_idx] += visit_delta

    def is_expanded(self):
        return len(self.children) > 0

    @property
    def q_value(self):
        if self.visit_count == 0:
            return - self.parent.q_value if self.parent else 0.0
        return self.value_sum / self.visit_count

    def best_child_puct_idx(self):
        if self.is_terminal_win:
            for i, move in enumerate(self.legal_moves):
                if move in self.children:
                    child = self.children[move]
                    if child.is_terminal and child.terminal_value == -1.0:
                        return i

        q_values = np.zeros(len(self.legal_moves), dtype=np.float32)
        for i, move in enumerate(self.legal_moves):
            if move in self.children:
                q_values[i] = -self.children[move].q_value
                if move in self.fatal_moves:
                    q_values[i] = -np.inf
        
        U = C_PUCT * self.child_priors * np.sqrt(max(1.0, self.visit_count)) / (1.0 + self.child_visits)
        puct = q_values + U
        return np.argmax(puct)


class GuiMCTS:
    def __init__(self, model, encoder, board_encoder):
        self.model = model
        self.encoder = encoder
        self.board_encoder = board_encoder
        self.stop_flag = False
        
        if not hasattr(self.model, '_fast_predict'):
            @tf.function(input_signature=[tf.TensorSpec(shape=(None, 8, 8, N_PLANES), dtype=tf.float32)])
            def fast_predict(x):
                return self.model(x, training=False)
            self.model._fast_predict = fast_predict
        self._fast_predict = self.model._fast_predict

    def start_continuous_search(self, root_board: chess.Board, max_simulations: int, emit_callback):
        self.stop_flag = False
        
        history_set = set()
        tmp_board = root_board.copy()
        while tmp_board.move_stack:
            tmp_board.pop()
            history_set.add(tmp_board._transposition_key())

        root = MCTSNode(root_board)
        root.history_set = history_set
        if len(root.legal_moves) == 0:
            emit_callback(root, 0, root.terminal_value if root.terminal_value is not None else 0.0)
            while not self.stop_flag:
                time.sleep(0.1)
            return

        root_eval = self._expand_node_single(root)

        # In der GUI fügen wir absichtlich kein Dirichlet-Noise hinzu,
        # damit die angezeigten "NN Priors" deterministisch und stabil bleiben.
        # Im selfplay.py bleibt das Noise für die Exploration natürlich aktiv!
        sims_done = 0
        last_emit = 0
        
        while not self.stop_flag:
            if max_simulations > 0 and sims_done >= max_simulations:
                if time.time() - last_emit > 1.0:
                    emit_callback(root, sims_done, root_eval)
                    last_emit = time.time()
                time.sleep(0.1)
                continue
                
            if len(root.legal_moves) == 0:
                emit_callback(root, sims_done, root_eval)
                break

            leaves = []
            paths = []

            batch_count = min(BATCH_SIZE, max_simulations - sims_done) if max_simulations > 0 else BATCH_SIZE
            if batch_count <= 0:
                continue

            for _ in range(batch_count):
                leaf, path = self._select_leaf(root)
                if leaf.is_terminal:
                    self._backpropagate(path, leaf.terminal_value)
                    sims_done += 1
                    continue
                if leaf.is_expanded():
                    self._remove_virtual_loss(path)
                    continue
                leaves.append(leaf)
                paths.append(path)

            if leaves:
                batch_in = np.stack([self.board_encoder.encode(leaf.board) for leaf in leaves], axis=0)
                result = self._fast_predict(tf.constant(batch_in))
                policy_batch = result[0].numpy()
                value_batch = result[1].numpy()

                for i, (leaf, path) in enumerate(zip(leaves, paths)):
                    self._expand_node(leaf, policy_batch[i])
                    # Wichtig: Value Berechnung P(win) - P(loss)
                    v = value_batch[i][0] - value_batch[i][2]
                    self._backpropagate(path, v)
                    sims_done += 1

            if time.time() - last_emit > 0.2:
                emit_callback(root, sims_done, root_eval)
                last_emit = time.time()

    def _select_leaf(self, node: MCTSNode):
        path = [node]
        while node.is_expanded() and not node.is_terminal:
            best_idx = node.best_child_puct_idx()
            best_move = node.legal_moves[best_idx]
            child = node.children[best_move]
            child.ensure_board()
            path.append(child)
            child.update_stats(1, VIRTUAL_LOSS)
            node = child
        return node, path

    def _expand_node(self, node: MCTSNode, policy_logits: np.ndarray):
        legal_indices = self.encoder.encode_batch(node.legal_moves)
        legal_logits = policy_logits[legal_indices]
        legal_logits = legal_logits - legal_logits.max()
        priors = np.exp(legal_logits, dtype=np.float32)
        priors /= (priors.sum() + 1e-8)

        num_children = len(node.legal_moves)
        node.child_priors = priors
        node.child_visits = np.zeros(num_children, dtype=np.float32)

        for i, move in enumerate(node.legal_moves):
            child = MCTSNode(board=None, parent=node, move=move, parent_action_idx=i)
            child.prior = priors[i]
            node.children[move] = child

    def _expand_node_single(self, node: MCTSNode):
        board_tensor = self.board_encoder.encode(node.board)
        batch_in = np.expand_dims(board_tensor, axis=0)
        result = self._fast_predict(tf.constant(batch_in))
        self._expand_node(node, result[0].numpy()[0])
        value_probs = result[1].numpy()[0]
        return float(value_probs[0] - value_probs[2])

    def _backpropagate(self, path: list[MCTSNode], value: float):
        # Kein Discount in der MCTS! Nur rohe invertierte Werte.
        for node in reversed(path[1:]):
            node.update_stats(0, value - VIRTUAL_LOSS)
            value = -value
        path[0].update_stats(1, value)

    def _remove_virtual_loss(self, path: list[MCTSNode]):
        for node in path[1:]:
            node.update_stats(-1, -VIRTUAL_LOSS)
