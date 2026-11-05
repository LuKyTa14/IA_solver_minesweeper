import os
import time
import matplotlib.pyplot as plt
from src.agents.mlp_evolutionary import EvolutionaryTrainer
from main_train_mlp import evaluar_agente  # usamos la misma funcion que mlp


def plot_evolution_curve(history, title_suffix="5x5", save_path="data/curva_aprendizaje_evolutivo_5x5.png"):
    gens = range(1, len(history["max_fitness"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(gens, history["max_fitness"], marker='o', color='crimson', label='Fitness Máximo (Mejor Individuo)')
    plt.plot(gens, history["avg_fitness"], linestyle='--', color='darkorange', label='Fitness Promedio (Población)')
    plt.title(f"Evolución del Fitness por Generación (DEAP - Ventana {title_suffix})")
    plt.xlabel("Generación")
    plt.ylabel("Puntaje de Fitness (Reglas de la Propuesta)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nGráfico de evolución guardado en: {save_path}")
    plt.show()


def test_modelo_guardado(pkl_path="models/name.pkl", difficulty="BEGINNER", num_games=500):
    """
    Cargar un modelo .pkl ya entrenado y ponerlo a jugar directamente sin volver a entrenarlo.
    """
    print(f"\nCargando modelo pre-entrenado desde: {pkl_path}...")
    loaded_agent = EvolutionaryTrainer.load(pkl_path)
    evaluar_agente(loaded_agent, difficulty=difficulty, num_games=num_games)

"""
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    start_train = time.time()

    # EVOLUTIVO CON VENTANA 5x5
    trainer_5x5 = EvolutionaryTrainer(
        hidden_layers=(16, 8),
        window_size=75
        difficulty="BEGINNER",
        pop_size=60,          # redes neuronales por generación
        generations=50,       # generaciones
        games_per_eval=25,    # Cada red juega x partidas por generacion para medir su fitness
        symmetry_mode=1       # Entrena y juega con cuantas rotaciones
    )

    best_evo_agent, history_5x5 = trainer_5x5.train()
    train_elapsed = time.time() - start_train
    print(f"\nTiempo total de entrenamiento evolutivo: {train_elapsed:.2f} s ({train_elapsed/60:.2f} min)")

    # Guardar el mejor individuo
    best_evo_agent.save("models/mlp_evolutionary_5x5(1_25).pkl")

    # Evaluamos en partidas nuevas
    evaluar_agente(best_evo_agent, difficulty="BEGINNER", num_games=1000)
    evaluar_agente(best_evo_agent, difficulty="INTERMEDIATE", num_games=500)

    # Curva de evolucion del Fitness
    plot_evolution_curve(history_5x5, title_suffix="5x5", save_path="data/curva_evolutivo_5x5(1_25).png")

"""
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)


    test_modelo_guardado(pkl_path="models/mlp_evolutionary_5x5(1_25).pkl", difficulty="BEGINNER", num_games=1000)
    test_modelo_guardado(pkl_path="models/mlp_evolutionary_5x5(1_25).pkl", difficulty="INTERMEDIATE", num_games=500)
    test_modelo_guardado(pkl_path="models/mlp_evolutionary_5x5(8_25).pkl", difficulty="BEGINNER", num_games=1000)
    test_modelo_guardado(pkl_path="models/mlp_evolutionary_5x5(8_25).pkl", difficulty="INTERMEDIATE", num_games=500)

    
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(1_25).pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(1_25).pkl", difficulty="INTERMEDIATE", num_games=500)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(8_25).pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(8_25).pkl", difficulty="INTERMEDIATE", num_games=500)