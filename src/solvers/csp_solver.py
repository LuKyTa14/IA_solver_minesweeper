import random
from src.environment.minesweeper_env import OCULTO, BANDERA
from src.solvers.single_point import SinglePointSolver

class CSPSolver(SinglePointSolver):
    """
    Adaptación de kqb/Minesweeper-CSP-Solver y Becerra (Equation-Strategy + CSP)
    """
    def solve_step(self):
        # 1. Primero corremos Single-Point (rápido) para limpiar lo trivial
        safe_moves = super().solve_step()
        if safe_moves:
            return safe_moves

        # 2. Armar las restricciones (igual a csp_model de kqb)
        # Cada restricción es: [set_de_coordenadas_ocultas, suma_de_minas_faltantes]
        cons = []
        for r in range(self.game.rows):
            for c in range(self.game.cols):
                val = self.game.my_board[r, c]
                if val > 0:
                    neighbors = self.get_neighbors(r, c)
                    scope = {n for n in neighbors if self.game.my_board[n[0], n[1]] == OCULTO}
                    flags = sum(1 for n in neighbors if self.game.my_board[n[0], n[1]] == BANDERA)
                    sum1 = int(val - flags)
                    if scope:
                        cons.append([scope, sum1])

        # Regla end-game de kqb: si quedan <= 20 celdas sin asignar, agregar restricción global
        unassigned = [
            (r, c) for r in range(self.game.rows) for c in range(self.game.cols)
            if self.game.my_board[r, c] == OCULTO
        ]
        total_flags = int((self.game.my_board == BANDERA).sum())
        remaining_mines = self.game.num_mines - total_flags
        if 0 < len(unassigned) <= 20 and remaining_mines >= 0:
            cons.append([set(unassigned), remaining_mines])

        # 3. Reducción de alcance por subconjuntos (líneas 56-65 de kqb/minesweeper_csp.py)
        # ex: c1=[v1,v2], c2=[v1,v2,v3] => reduce c2 a [v3] con suma c2_sum - c1_sum
        reduced = True
        while reduced:
            reduced = False
            cons.sort(key=lambda x: len(x[0]))
            new_safe = set()
            new_mines = set()

            for i in range(len(cons)):
                s1, sum1 = cons[i]
                if not s1:
                    continue
                # Deducción directa tras reducción
                if sum1 == 0:
                    new_safe.update(s1)
                    s1.clear()
                    continue
                elif sum1 == len(s1):
                    new_mines.update(s1)
                    s1.clear()
                    continue

                for j in range(i + 1, len(cons)):
                    s2, sum2 = cons[j]
                    if s1 and s1.issubset(s2) and s1 != s2:
                        cons[j][0] = s2 - s1
                        cons[j][1] = sum2 - sum1
                        reduced = True

            for (mr, mc) in new_mines:
                self.game.my_board[mr, mc] = BANDERA
            if new_safe:
                safe_moves.extend(list(new_safe))

            cons = [c for c in cons if len(c[0]) > 0]

        if safe_moves:
            return list(set(safe_moves))

        # 4. Backtracking CSP por componentes conexas (equivalente a BT + prop_GAC de kqb)
        self._last_probabilities = {}
        components = self._get_connected_components(cons)

        for comp_vars, comp_cons in components:
            if len(comp_vars) > 18:  # Límite de seguridad para evitar explosión exponencial
                continue
            solutions = self._backtrack_solutions(comp_vars, comp_cons)
            if not solutions:
                continue

            num_sols = len(solutions)
            for idx, cell in enumerate(comp_vars):
                mine_count = sum(sol[idx] for sol in solutions)
                prob = mine_count / num_sols
                self._last_probabilities[cell] = prob
                if mine_count == 0:
                    safe_moves.append(cell)
                elif mine_count == num_sols:
                    self.game.my_board[cell[0], cell[1]] = BANDERA

        return list(set(safe_moves))


    def _get_connected_components(self, cons):
        """Agrupa restricciones que comparten variables para resolverlas independientemente."""
        all_vars = list({v for s, _ in cons for v in s})
        visited = set()
        components = []

        for v in all_vars:
            if v in visited:
                continue
            comp_vars = set()
            comp_cons = []
            queue = [v]
            while queue:
                curr = queue.pop()
                if curr in comp_vars:
                    continue
                comp_vars.add(curr)
                visited.add(curr)
                for s, sum_val in cons:
                    if curr in s:
                        if (s, sum_val) not in comp_cons:
                            comp_cons.append((s, sum_val))
                        for neighbor_var in s:
                            if neighbor_var not in comp_vars:
                                queue.append(neighbor_var)
            components.append((list(comp_vars), comp_cons))
        return components


    def _backtrack_solutions(self, variables, constraints):
        """Encuentra todas las asignaciones {0, 1} que satisfacen las ecuaciones."""
        var_idx = {v: i for i, v in enumerate(variables)}
        indexed_cons = [([var_idx[v] for v in s], sum_val) for s, sum_val in constraints]
        assignment = [None] * len(variables)
        solutions = []

        def is_consistent(step):
            for idxs, target_sum in indexed_cons:
                assigned_sum = 0
                unassigned_count = 0
                for i in idxs:
                    if assignment[i] is None:
                        unassigned_count += 1
                    else:
                        assigned_sum += assignment[i]
                # Poda GAC: si ya nos pasamos de la suma, o no alcanzan las restantes para llegar
                if assigned_sum > target_sum or (assigned_sum + unassigned_count) < target_sum:
                    return False
            return True

        def backtrack(step):
            if step == len(variables):
                solutions.append(assignment.copy())
                return
            for val in (0, 1):
                assignment[step] = val
                if is_consistent(step):
                    backtrack(step + 1)
            assignment[step] = None

        backtrack(0)
        return solutions


    def choose_move(self):
        """Elige jugada segura; si debe adivinar, usa la menor probabilidad del CSP o esquinas (como kqb)."""
        if self.game.current_move_index == 0:
            return (self.game.rows // 2, self.game.cols // 2, False)

        safe_moves = self.solve_step()
        if safe_moves:
            return (*safe_moves[0], False)

        # Si el CSP calculó probabilidades exactas en la frontera, elegir la más baja
        if hasattr(self, "_last_probabilities") and self._last_probabilities:
            best_cell = min(self._last_probabilities, key=self._last_probabilities.get)
            return (*best_cell, True)

        # Heurística guess_move() de kqb: priorizar esquinas libres, sino aleatorio
        corners = [
            (0, 0), (0, self.game.cols - 1),
            (self.game.rows - 1, 0), (self.game.rows - 1, self.game.cols - 1)
        ]
        for (cr, cc) in corners:
            if self.game.my_board[cr, cc] == OCULTO:
                return (cr, cc, True)

        hidden_cells = [
            (r, c) for r in range(self.game.rows) for c in range(self.game.cols)
            if self.game.my_board[r, c] == OCULTO
        ]
        r, c = random.choice(hidden_cells)
        return (r, c, True)