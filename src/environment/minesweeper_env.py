import numpy as np
from collections import deque

# Niveles de dificultad
DIFFICULTIES = {
    "BEGINNER": (9, 9, 10),       # Densidad: 12.3%
    "INTERMEDIATE": (16, 16, 40), # Densidad: 15.6%
    "EXPERT": (16, 30, 99),       # Estandar Windows / Tesis Becerra 
    "ADVANCED": (24, 24, 99)      # Estandar GeeksforGeeks
}

# Codificacion numerica para my_board (lo que ve el agente)
OCULTO = -1
BANDERA = -2
LIMITE = -3  # Padding para cuando la ventana 5x5 sale del tablero

class MinesweeperGame:
    """
    Motor de Buscaminas basado en la arquitectura de doble tablero (realBoard / myBoard)
    adaptado para el agentes y extraccion de ventanas deslizantes.
    """
    def __init__(self, difficulty="BEGINNER", safe_first_neighborhood=True, 
                rows=None, cols=None, num_mines=None, mine_density=None):
        
        # Valores desde dificultad
        diff_key = difficulty.upper()
        if diff_key not in DIFFICULTIES:
            raise ValueError(f"Dificultad '{difficulty}' no válida. Usa: {list(DIFFICULTIES.keys())}")
        
        base_rows, base_cols, base_mines = DIFFICULTIES[diff_key]

        # Sobreescribir filas/columnas y minas si se arma un juego personalizado
        self.rows = rows if rows is not None else base_rows
        self.cols = cols if cols is not None else base_cols

        if mine_density is not None:
            self.num_mines = int(round(self.rows * self.cols * mine_density))
        elif num_mines is not None:
            self.num_mines = num_mines
        else:
            self.num_mines = base_mines

        self.difficulty = diff_key
        self.safe_first_neighborhood = safe_first_neighborhood
        self.reset()

    def reset(self):
        # Equivalente a realBoard (1 = Mina '*', 0 = Libre '-')
        self.real_board = np.zeros((self.rows, self.cols), dtype=np.int8)
        # Matriz precalculada con el conteo de minas adyacentes (0 a 8)
        self.adjacent_counts = np.zeros((self.rows, self.cols), dtype=np.int8)
        # Equivalente a myBoard: inicia todo en OCULTO (-1, equivalente a '-' en C++)
        self.my_board = np.full((self.rows, self.cols), OCULTO, dtype=np.int8)

        self.moves_left = (self.rows * self.cols) - self.num_mines
        self.current_move_index = 0
        self.game_over = False
        self.won = False

        self._place_mines()
        return self.my_board

    def is_valid(self, row, col):
        """Equivalente a isValid(row, col) en C++."""
        return (0 <= row < self.rows) and (0 <= col < self.cols)

    def is_mine(self, row, col):
        """Equivalente a isMine(row, col) en C++."""
        return self.real_board[row, col] == 1

    def _place_mines(self):
        """Equivalente a placeMines() en C++, seleccionando posiciones unicas sin reemplazo."""
        total_cells = self.rows * self.cols
        mine_indices = np.random.choice(total_cells, size=self.num_mines, replace=False)
        for idx in mine_indices:
            r, c = divmod(idx, self.cols)
            self.real_board[r, c] = 1
        self._update_all_adjacent_counts()

    def _update_all_adjacent_counts(self):
        """Calcula countAdjacentMines para todo el tablero."""
        for r in range(self.rows):
            for c in range(self.cols):
                if self.real_board[r, c] == 0:
                    r_min, r_max = max(0, r - 1), min(self.rows, r + 2)
                    c_min, c_max = max(0, c - 1), min(self.cols, c + 2)
                    self.adjacent_counts[r, c] = np.sum(self.real_board[r_min:r_max, c_min:c_max])

    def replace_mine(self, row, col):
        """
        Equivalente a replaceMine(row, col) de C++.
        Si safe_first_neighborhood=True (Becerra), despeja tambien las 8 vecinas para garantizar un '0'.
        """
        protected = {(row, col)}
        if self.safe_first_neighborhood:
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if self.is_valid(row + dr, col + dc):
                        protected.add((row + dr, col + dc))

        # Contar cuantas minas hay dentro de la zona protegida
        mines_to_move = 0
        for (pr, pc) in protected:
            if self.real_board[pr, pc] == 1:
                self.real_board[pr, pc] = 0
                mines_to_move += 1

        if mines_to_move > 0:
            # Buscar celdas vacantes fuera de la zona protegida
            vacant = [
                (r, c) for r in range(self.rows) for c in range(self.cols)
                if self.real_board[r, c] == 0 and (r, c) not in protected
            ]
            chosen = np.random.choice(len(vacant), size=mines_to_move, replace=False)
            for idx in chosen:
                vr, vc = vacant[idx]
                self.real_board[vr, vc] = 1
            # Recalcular pistas tras mover las minas
            self._update_all_adjacent_counts()

    def play_move(self, row, col):
        """
        Equivalente al paso dentro de playMinesweeper y playMinesweeperUtil en C++.
        Ejecuta la jugada en (row, col) y actualiza el estado.
        """
        if self.game_over or not self.is_valid(row, col) or self.my_board[row, col] >= 0:
            return self.my_board, self.game_over, self.won

        # Garantizar primer movimiento seguro (currentMoveIndex == 0)
        if self.current_move_index == 0:
            self.replace_mine(row, col)
        
        self.current_move_index += 1

        # Caso 1: Piso una mina -> Pierde
        if self.is_mine(row, col):
            self.game_over = True
            self.won = False
            return self.my_board, self.game_over, self.won

        # Caso 2: Celda segura -> Revelar (y expandir si count == 0, igual a playMinesweeperUtil)
        queue = deque([(row, col)])
        while queue:
            curr_r, curr_c = queue.popleft()
            if self.my_board[curr_r, curr_c] >= 0:
                continue

            count = self.adjacent_counts[curr_r, curr_c]
            self.my_board[curr_r, curr_c] = count
            self.moves_left -= 1

            if count == 0:
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        nr, nc = curr_r + dr, curr_c + dc
                        if self.is_valid(nr, nc) and self.my_board[nr, nc] < 0:
                            if not self.is_mine(nr, nc):
                                queue.append((nr, nc))

        # Verificar condicion de victoria: (gameOver == false) && (movesLeft == 0)
        if self.moves_left == 0:
            self.game_over = True
            self.won = True

        return self.my_board, self.game_over, self.won


    # =========================================================================
    # METODOS PARA LA RED NEURONAL (Ventanas deslizantes y Celdas Frontera)
    # =========================================================================

    def get_frontier_cells(self):
        """Devuelve lista de coordenadas (r, c) ocultas adyacentes a alguna pista revelada."""
        frontier = []
        for r in range(self.rows):
            for c in range(self.cols):
                if self.my_board[r, c] == OCULTO:
                    r_min, r_max = max(0, r - 1), min(self.rows, r + 2)
                    c_min, c_max = max(0, c - 1), min(self.cols, c + 2)
                    if np.any(self.my_board[r_min:r_max, c_min:c_max] >= 0):
                        frontier.append((r, c))
        return frontier

    def extract_window(self, row, col, window_size=5):
        """
        Extrae la ventana local (5x5 -> 25 neuronas) centrada en (row, col).
        Para 3x3, 5x5 o 7x7 maneja automaticamente el padding en los bordes.
        """
        pad_before = window_size // 2
        pad_after = window_size - pad_before - 1
        padded = np.pad(
            self.my_board,
            pad_width=((pad_before, pad_after), (pad_before, pad_after)),
            mode='constant',
            constant_values=LIMITE
        )
        window = padded[row : row + window_size, col : col + window_size]
        return window.flatten().astype(np.float32)

    def print_board(self, reveal_mines=False):
        """Equivalente a printBoard() y cheatMinesweeper() de C++ para depurar en consola."""
        header = "    " + " ".join(f"{c:2d}" for c in range(self.cols))
        print(header + "\n")
        for r in range(self.rows):
            row_str = f"{r:2d}  "
            for c in range(self.cols):
                if reveal_mines and self.real_board[r, c] == 1:
                    ch = " *"
                elif self.my_board[r, c] == OCULTO:
                    ch = " -"
                elif self.my_board[r, c] == BANDERA:
                    ch = " F"
                else:
                    ch = f"{self.my_board[r, c]:2d}"
            print(row_str + "".join(
                (" *" if (reveal_mines and self.real_board[r, c] == 1)
                 else (" -" if self.my_board[r, c] == OCULTO else f"{self.my_board[r, c]:2d}"))
                for c in range(self.cols)
            ))



if __name__ == "__main__":
    game = MinesweeperGame("BEGINNER", safe_first_neighborhood=True)
    print("=== TABLERO INICIAL (Oculto) ===")
    game.print_board()

    # Primer clic seguro?
    print("\n=== DESPUÉS DEL 1er CLIC ===")
    game.play_move(2, 2)
    game.print_board()

    print(f"\nCasillas seguras restantes: {game.moves_left}")
    print(f"Frontera detectada ({len(game.get_frontier_cells())} celdas): {game.get_frontier_cells()[:5]}...")