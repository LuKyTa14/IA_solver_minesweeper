import numpy as np
import time
from tqdm import tqdm
from src.environment.minesweeper_env import MinesweeperGame, BANDERA, OCULTO
from src.solvers.single_point import SinglePointSolver
from src.solvers.csp_solver import CSPSolver

def test_solver(solver_class, num_games=1000):
    """Probar que los solvers andan y medir su Win Rate."""
    wins = 0
    for _ in range(num_games):
        game = MinesweeperGame(difficulty="BEGINNER")
        solver = solver_class(game)
        while not game.game_over:
            r, c, _ = solver.choose_move()
            game.play_move(r, c)
        if game.won:
            wins += 1
    print(f"[{solver_class.__name__}] Partidas: {num_games} | Ganadas: {wins} | Win Rate: {wins/num_games:.2%}")


def generar_dataset(num_games=5000, window_size=5, output_path="data/name.npz"):
    """Juega el CSP Solver y guarda el dataset (ventana, etiqueta_real_mina)."""
    X_windows = []
    y_labels = []

    for i in range(num_games):
        game = MinesweeperGame(difficulty="EXPERT")
        solver = CSPSolver(game)
        seen_in_game = set()        # para no repetir juegadas en el dataset

        while not game.game_over:
            if game.current_move_index > 0:
                board_backup = game.my_board.copy()
                game.my_board[game.my_board == BANDERA] = OCULTO

                frontera = game.get_frontier_cells()
                for (fr, fc) in frontera:
                    window = game.extract_window(fr, fc, window_size=window_size)   # saca una foto de todas la casillas fronteras
                    win_key = (fr, fc, window.tobytes())                            # ventana + coordenada para codificar en bytes y no guardar la misma foto
                    if win_key not in seen_in_game:
                        seen_in_game.add(win_key)
                        X_windows.append(window)
                        y_labels.append(game.real_board[fr, fc])

                game.my_board = board_backup

            r, c, _ = solver.choose_move()
            game.play_move(r, c)

        if (i + 1) % 500 == 0:
            print(f"Progreso recolección: {i + 1}/{num_games} partidas | Muestras: {len(X_windows)}")
        
    X = np.array(X_windows, dtype=np.float32)
    y = np.array(y_labels, dtype=np.int8)
    np.savez_compressed(output_path, X=X, y=y)
    print(f"Dataset guardado en {output_path}: X shape={X.shape}, y shape={y.shape}")


def inspect_dataset(path="data/name.npz"):
    data = np.load(path)
    X = data["X"]
    y = data["y"]
    print(f"Total de ventanas recolectadas: {len(X)}")
    print(f"Forma de X (entradas): {X.shape} | Forma de y (etiquetas): {y.shape}")
    print(f"Proporción de minas en la frontera: {np.mean(y):.2%}\n")

    # primera ventana de ejemplo reconstruida en 5x5
    idx = 10
    print(f"=== Ejemplo de Muestra #{idx} ===")
    print("Ventana 5x5 que recibe la Red (X):")
    print(X[idx].reshape(5, 5).astype(int))
    print(f"Respuesta real en la casilla central (y): {y[idx]} ({'MINA' if y[idx]==1 else 'SEGURA'})")


if __name__ == "__main__":
    start_time = time.time()
    # print("Rendimiento de los algoritmos estáticos:")
    
    # test_solver(SinglePointSolver, num_games=1000)
    # test_solver(CSPSolver, num_games=1000)

    # generar_dataset(num_games=1000, window_size=3, output_path="data/dataset_3x3(E-5000).npz")
    # generar_dataset(num_games=1000, window_size=5, output_path="data/dataset_5x5(E-5000).npz")
    # generar_dataset(num_games=1000, window_size=7, output_path="data/dataset_7x7(E-5000).npz")

    print(f"\nTiempo total: {(time.time() - start_time)/60:.2f} min")
    inspect_dataset(path="data/dataset_5x5(MASTER).npz")

