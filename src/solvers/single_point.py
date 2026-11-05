import random
from src.environment.minesweeper_env import OCULTO, BANDERA

class SinglePointSolver:
    """Implementacion del Algorithm Naive Single Point (Becerra)."""
    def __init__(self, game):
        self.game = game

    def get_neighbors(self, r, c):
        neighbors = []
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if self.game.is_valid(nr, nc):
                    neighbors.append((nr, nc))
        return neighbors


    def solve_step(self):
        """
        Busca jugadas 100% seguras usando Single-Point.
        Marca minas con BANDERA (-2) y devuelve una lista de jugadas seguras [(r, c), ...].
        Si no hay jugadas deducibles, devuelve lista vacía [].
        """
        safe_moves = set()
        changed = True

        # Repetir mientras se sigan marcando nuevas banderas (cascada lógica)
        while changed:
            changed = False
            for r in range(self.game.rows):
                for c in range(self.game.cols):
                    val = self.game.my_board[r, c]
                    if val <= 0:  # Ignorar ocultas (-1), banderas (-2) y ceros (0)
                        continue

                    neighbors = self.get_neighbors(r, c)
                    unmarked = [(nr, nc) for (nr, nc) in neighbors if self.game.my_board[nr, nc] == OCULTO]
                    flagged = [(nr, nc) for (nr, nc) in neighbors if self.game.my_board[nr, nc] == BANDERA]

                    if not unmarked:
                        continue

                    # Regla isAFN(x): Todas las vecinas sin marcar son SEGURAS
                    if val == len(flagged):
                        for cell in unmarked:
                            safe_moves.add(cell)

                    # Regla isAMN(x): Todas las vecinas sin marcar son MINAS
                    elif val - len(flagged) == len(unmarked):
                        for (nr, nc) in unmarked:
                            self.game.my_board[nr, nc] = BANDERA
                            changed = True

        return list(safe_moves)


    def choose_move(self):
        """Devuelve (r, c, is_guess) para ejecutar en el juego."""
        if self.game.current_move_index == 0:
            return (self.game.rows // 2, self.game.cols // 2, False)

        safe_moves = self.solve_step()
        if safe_moves:
            return (*safe_moves[0], False)

        # Si S está vacío: Select-Random-Square() entre las ocultas
        hidden_cells = [
            (r, c) for r in range(self.game.rows) for c in range(self.game.cols)
            if self.game.my_board[r, c] == OCULTO
        ]
        r, c = random.choice(hidden_cells)
        return (r, c, True)