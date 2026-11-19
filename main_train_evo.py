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

    # =========================================================================
    # ENTRENAMIENTO EVOLUTIVO - VENTANA 7x7
    # =========================================================================
    start_train_7x7 = time.time()
    trainer_7x7 = EvolutionaryTrainer(
        hidden_layers=(24,),           # 24 neuronas para que el cromosoma no se descontrole (~10.600 pesos)
        window_size=7,
        difficulty="BEGINNER",
        pop_size=120,                  
        generations=150,               
        games_per_eval=50,             
        seed_replace_ratio=0.20,       
        symmetry_mode=8,               
        cx_prob=0.7,                   
        mut_prob=0.4,                  
        tournsize=4,                   
        elite_size=6                   
    )

    best_evo_agent_7x7, history_7x7 = trainer_7x7.train()

    train_elapsed_7x7 = time.time() - start_train_7x7
    print(f"\nTiempo total de entrenamiento evolutivo (7x7): {train_elapsed_7x7/3600:.2f} horas")

    best_evo_agent_7x7.save("models/mlp_evolutionary_7x7.pkl")

    print("\n=== EVALUACIÓN DEL CAMPEÓN EVOLUTIVO 7x7 ===")
    best_evo_agent_7x7.symmetry_mode = 8
    evaluar_agente(best_evo_agent_7x7, difficulty="BEGINNER", num_games=1000)
    evaluar_agente(best_evo_agent_7x7, difficulty="INTERMEDIATE", num_games=500)

    plot_evolution_curve(history_7x7, title_suffix="7x7 (150 Gen)", save_path="data/curva_evolutivo_7x7.png")




    # =========================================================================
    # ENTRENAMIENTO EVOLUTIVO  - VENTANA 3x3
    # =========================================================================
    start_train_3x3 = time.time()
    trainer_3x3 = EvolutionaryTrainer(
        hidden_layers=(16,),           # 16 neuronas. Cromosoma ultra compacto (~1.300 pesos)
        window_size=3,
        difficulty="BEGINNER",
        pop_size=120,                  
        generations=150,               
        games_per_eval=50,             
        seed_replace_ratio=0.20,       
        symmetry_mode=8,               
        cx_prob=0.7,                   
        mut_prob=0.4,                  
        tournsize=4,                   
        elite_size=6                   
    )

    best_evo_agent_3x3, history_3x3 = trainer_3x3.train()
    
    train_elapsed_3x3 = time.time() - start_train_3x3
    print(f"\nTiempo total de entrenamiento evolutivo (3x3): {train_elapsed_3x3/3600:.2f} horas")

    best_evo_agent_3x3.save("models/mlp_evolutionary_3x3.pkl")

    print("\n=== EVALUACIÓN DEL CAMPEÓN EVOLUTIVO 3x3 ===")
    best_evo_agent_3x3.symmetry_mode = 8
    evaluar_agente(best_evo_agent_3x3, difficulty="BEGINNER", num_games=1000)
    evaluar_agente(best_evo_agent_3x3, difficulty="INTERMEDIATE", num_games=500)

    plot_evolution_curve(history_3x3, title_suffix="3x3 - 150 Generaciones", save_path="data/curva_evolutivo_3x3.png")

    # =========================================================================
    # ENTRENAMIENTO EVOLUTIVO (DEAP) - VENTANA 5x5
    # =========================================================================
    trainer_5x5 = EvolutionaryTrainer(
        hidden_layers=(24,),           # Una sola capa oculta de 24 neuronas. Cromosoma compacto (~5.400 pesos)
        window_size=5,
        difficulty="BEGINNER",
        pop_size=120,                  # 120 individuos por generación (mayor diversidad genética)
        generations=150,               # 150 generaciones para darle tiempo a evolucionar la lógica
        games_per_eval=50,             # 50 partidas por individuo
        seed_replace_ratio=0.20,       # Renueva 10 tableros (20%) por generación (Sliding Window)
        symmetry_mode=8,               # Como entrena
        cx_prob=0.7,                   # 70% de probabilidad de cruza
        mut_prob=0.4,                  # 40% de probabilidad de mutación
        tournsize=4,                   # Torneos de 4 individuos
        elite_size=6                   # Salva a los 6 mejores de cada generación
    )

    best_evo_agent, history_5x5 = trainer_5x5.train()
    
    train_elapsed = time.time() - start_train
    print(f"\nTiempo total de entrenamiento evolutivo: {train_elapsed/3600:.2f} horas")

    best_evo_agent.save("models/mlp_evolutionary_5x5.pkl")

    print("\n=== EVALUACIÓN DEL CAMPEÓN EVOLUTIVO ===")
    best_evo_agent.symmetry_mode = 8
    evaluar_agente(best_evo_agent, difficulty="BEGINNER", num_games=1000)
    evaluar_agente(best_evo_agent, difficulty="INTERMEDIATE", num_games=500)

    plot_evolution_curve(history_5x5, title_suffix="5x5 - 150 Generaciones", save_path="data/curva_evolutivo_5x5.png")
"""
    


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)


    test_modelo_guardado(pkl_path="models/mlp_evolutionary_3x3.pkl", difficulty="EXPERT", num_games=250)
    test_modelo_guardado(pkl_path="models/mlp_evolutionary_5x5.pkl", difficulty="EXPERT", num_games=250)
    test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7.pkl", difficulty="EXPERT", num_games=250)

    
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(1_25).pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(1_25).pkl", difficulty="INTERMEDIATE", num_games=500)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(8_25).pkl", difficulty="BEGINNER", num_games=1000)
    # test_modelo_guardado(pkl_path="models/mlp_evolutionary_7x7(8_25).pkl", difficulty="INTERMEDIATE", num_games=500)
