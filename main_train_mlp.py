import os
import time
import numpy as np
import matplotlib.pyplot as plt
from src.environment.minesweeper_env import MinesweeperGame
from src.agents.mlp_backprop import MLPBackpropAgent


def evaluar_agente(agent, difficulty="BEGINNER", num_games=1000):
    """
    Hace jugar a la Red Neuronal partidas completas en vivo y calcula todas las métricas de eficacia.
    """
    wins = 0
    pasos_sobrevidos = []
    progreso_game = []

    start_time = time.time()

    for _ in range(num_games):
        game = MinesweeperGame(difficulty=difficulty, safe_first_neighborhood=True)
        total_seguras = (game.rows * game.cols) - game.num_mines

        while not game.game_over:
            r, c = agent.choose_move(game)
            game.play_move(r, c)
        pasos_sobrevidos.append(game.current_move_index)

        if game.won:
            wins += 1
        else:
            # Porcentaje del tablero seguro despejado antes de fallar
            celdas_acertadas = total_seguras - game.moves_left
            progreso_game.append((celdas_acertadas / total_seguras) * 100.0)

    elapsed = time.time() - start_time
    win_rate = (wins / num_games) * 100.0
    avg_steps = np.mean(pasos_sobrevidos)
    avg_loss_progress = np.mean(progreso_game) if progreso_game else 100.0

    print(f"\n=== DESEMPEÑO JUGANDO EN VIVO ({difficulty} - {num_games} partidas | Ventana {agent.window_size}x{agent.window_size}) ===")
    print(f"-> Win Rate:                  {win_rate:.2f}% ({wins}/{num_games})")
    print(f"-> Pasos sobrevividos (media): {avg_steps:.1f} pasos")
    print(f"-> Progreso medio en derrotas: {avg_loss_progress:.2f}% del tablero despejado")
    print(f"-> Tiempo total de simulación: {elapsed:.2f} s ({elapsed/num_games*1000:.2f} ms/partida)")

    return win_rate, avg_steps, avg_loss_progress


def plot_learning_curve(loss_curve, title_suffix="5x5", save_path="data/name.png"):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(loss_curve) + 1), loss_curve, marker='o', color='royalblue', label=f'Training Log-Loss ({title_suffix})')
    plt.title(f"Curva de Aprendizaje del MLP - Ventana {title_suffix}")
    plt.xlabel("Época")
    plt.ylabel("Error (Binary Cross-Entropy / Log-Loss)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nGráfico de curva de aprendizaje guardado en: {save_path}")
    plt.show()


def test_modelo_guardado(pkl_path="models/mlp_backprop_5x5.pkl", difficulty="BEGINNER", num_games=500):
    """
    Cargar un modelo .pkl ya entrenado y ponerlo a jugar directamente sin volver a entrenarlo.
    """
    print(f"\nCargando modelo pre-entrenado desde: {pkl_path}...")
    loaded_agent = MLPBackpropAgent.load(pkl_path)
    loaded_agent.symmetry_mode = 8
    evaluar_agente(loaded_agent, difficulty=difficulty, num_games=num_games)

"""
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    test_path = None  # Usa 80% Train / 20% Test automáticamente

    # =========================================================================
    # MODELO 1: VENTANA 3x3 (9 celdas -> Centro simétrico)
    print("\n" + "="*60)
    print("ENTRENANDO MODELO CON VENTANA 3x3")
    print("="*60)
    train_path_3x3 = "data/dataset_3x3(MASTER).npz"
    agent_3x3 = MLPBackpropAgent(hidden_layers=(64, 32), learning_rate=0.001, max_iter=40, window_size=3)
    metrics_3x3 = agent_3x3.train_from_npz(train_path_3x3)
    agent_3x3.save("models/mlp_backprop_3x3.pkl")
    # evaluar_agente(agent_3x3, difficulty="BEGINNER", num_games=1000)
    # evaluar_agente(agent_3x3, difficulty="INTERMEDIATE", num_games=500)
    # evaluar_agente(agent_3x3, difficulty="EXPERT", num_games=200)
    plot_learning_curve(metrics_3x3["loss_curve"], title_suffix="3x3", save_path="data/curva_aprendizaje_3x3.png")


    # =========================================================================
    # MODELO 2: VENTANA 5x5 (25 celdas -> Centro simétrico) 
    print("\n" + "="*60)
    print("ENTRENANDO MODELO CON VENTANA 5x5")
    print("="*60)
    train_path_5x5 = "data/dataset_5x5(MASTER).npz"
    agent_5x5 = MLPBackpropAgent(hidden_layers=(128, 64), learning_rate=0.001, max_iter=40, window_size=5)
    metrics_5x5 = agent_5x5.train_from_npz(train_path_5x5)
    agent_5x5.save("models/mlp_backprop_5x5.pkl")
    # evaluar_agente(agent_5x5, difficulty="BEGINNER", num_games=1000)
    # evaluar_agente(agent_5x5, difficulty="INTERMEDIATE", num_games=500)
    # evaluar_agente(agent_5x5, difficulty="EXPERT", num_games=200)
    plot_learning_curve(metrics_5x5["loss_curve"], title_suffix="5x5", save_path="data/curva_aprendizaje_5x5.png")


    # =========================================================================
    # MODELO 3: VENTANA 7x7 (49 celdas -> Centro simétrico) 
    print("\n" + "="*60)
    print("ENTRENANDO MODELO CON VENTANA 7x7")
    print("="*60)
    train_path_7x7 = "data/dataset_7x7(MASTER).npz"
    agent_7x7 = MLPBackpropAgent(hidden_layers=(128, 64), learning_rate=0.001, max_iter=40, window_size=7)
    metrics_7x7 = agent_7x7.train_from_npz(train_path_7x7)
    agent_7x7.save("models/mlp_backprop_7x7.pkl")
    # evaluar_agente(agent_7x7, difficulty="BEGINNER", num_games=1000)
    # evaluar_agente(agent_7x7, difficulty="INTERMEDIATE", num_games=500)
    # evaluar_agente(agent_7x7, difficulty="EXPERT", num_games=200)
    plot_learning_curve(metrics_7x7["loss_curve"], title_suffix="7x7", save_path="data/curva_aprendizaje_7x7.png")


"""
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    # test_modelo_guardado(pkl_path="models/mlp_backprop_3x3.pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_backprop_3x3.pkl", difficulty="INTERMEDIATE", num_games=500)
    test_modelo_guardado(pkl_path="models/mlp_backprop_3x3.pkl", difficulty="EXPERT", num_games=250)
    # test_modelo_guardado(pkl_path="models/mlp_backprop_5x5.pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_backprop_5x5.pkl", difficulty="INTERMEDIATE", num_games=500)
    test_modelo_guardado(pkl_path="models/mlp_backprop_5x5.pkl", difficulty="EXPERT", num_games=250)
    # test_modelo_guardado(pkl_path="models/mlp_backprop_7x7.pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_backprop_7x7.pkl", difficulty="INTERMEDIATE", num_games=500)
    test_modelo_guardado(pkl_path="models/mlp_backprop_7x7.pkl", difficulty="EXPERT", num_games=250)

