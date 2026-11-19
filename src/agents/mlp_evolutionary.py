import random
import pickle
import multiprocessing
import numpy as np
from deap import base, creator, tools
from src.environment.minesweeper_env import MinesweeperGame, OCULTO, LIMITE
from src.agents.mlp_backprop import MLPBackpropAgent
from src.environment.minesweeper_env import OCULTO
from src.solvers.csp_solver import CSPSolver 

# NIVEL GLOBAL (Obligatorio usar 'weights=(1.0,)' en inglés para DEAP
# y dejarlo afuera de las clases para que multiprocessing funcione en Windows)
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


class MLPEvolutionaryAgent(MLPBackpropAgent):
    """
    Hereda toda la estructura, preprocesamiento, forward() y choose_move()
    de MLPBackpropAgent. Calcula automáticamente cuántos canales devuelve procesar_windows.
    """
    def __init__(self, hidden_layers=(32, 16), window_size=5, weights_vector=None):
        super().__init__(hidden_layers=hidden_layers, window_size=window_size)
        
        # DETECCION AUTOMATICA DE DIMENSION DE ENTRADA
        dummy_window = np.zeros((1, window_size * window_size), dtype=np.float32)
        self.input_dim = self.procesar_windows(dummy_window).shape[1]

        self.layer_dims = [self.input_dim] + list(hidden_layers) + [1]

        self.shapes = []
        self.total_pesos = 0
        for i in range(len(self.layer_dims) - 1):
            in_d = self.layer_dims[i]
            out_d = self.layer_dims[i + 1]
            self.shapes.append(((in_d, out_d), (out_d,)))
            self.total_pesos += (in_d * out_d) + out_d

        if weights_vector is not None:
            self.pesos_from_vector(weights_vector)
        else:
            init_vector = np.random.normal(0.0, 0.5, size=self.total_pesos)
            self.pesos_from_vector(init_vector)

    def pesos_from_vector(self, vector_plano):
        """Desempaqueta el cromosoma plano de DEAP en self.pesos y self.bias."""
        self.pesos = []
        self.bias = []
        idx = 0
        array = np.asarray(vector_plano, dtype=np.float32)

        for w_shape, b_shape in self.shapes:
            w_size = w_shape[0] * w_shape[1]
            b_size = b_shape[0]

            W = array[idx : idx + w_size].reshape(w_shape)
            idx += w_size
            b = array[idx : idx + b_size].reshape(b_shape)
            idx += b_size

            self.pesos.append(W)
            self.bias.append(b)
        self.is_trained = True


# FUNCION DE FITNESS --> Premia decisiones
def evaluar_fitness_individual(args):
    """
    Evalúa la capacidad de toma de decisiones de la red neuronal.
    Incorpora al Juez Lógico (CSP) únicamente en el momento de la muerte
    para diferenciar ignorancia de mala suerte, optimizando el rendimiento.
    """
    individual_weights, hidden_layers, window_size, games_config, symmetry_mode = args
    agent = MLPEvolutionaryAgent(
        hidden_layers=hidden_layers,
        window_size=window_size,
        weights_vector=individual_weights
    )
    agent.symmetry_mode = symmetry_mode

    total_score = 0
    for seed, diff in games_config:
        np.random.seed(seed)
        game = MinesweeperGame(difficulty=diff, safe_first_neighborhood=True)
        total_seguras = (game.rows * game.cols) - game.num_mines

        fatal_r, fatal_c = -1, -1

        while not game.game_over:
            r, c = agent.choose_move(game)
            game.play_move(r, c)
            
            # Si esta jugada detonó una mina, guardamos la coordenada exacta
            if game.game_over and not game.won:
                fatal_r, fatal_c = r, c

        decisions_survived = max(0, (game.current_move_index - 1) if not game.won else game.current_move_index)
        progreso_ratio = (total_seguras - game.moves_left) / total_seguras

        # 1. EL MOTOR PRINCIPAL: Trabajo duro (crecimiento constante)
        score = float(decisions_survived) * 10.0  

        # 2. PROGRESO: Lineal (no al cuadrado)
        score += 100.0 * progreso_ratio

        # 3. EVALUACIÓN FINAL Y CASTIGOS
        if game.won:
            # Bono simbólico por resolver el tablero completo
            score += 20.0  
        else:
            # 4. EL JUEZ LÓGICO (Intervención del Oráculo CSP)
            # Revertimos la casilla fatal a OCULTO temporalmente para que el 
            # oráculo vea el tablero EXACTAMENTE como lo vio la red neuronal.
            game.my_board[fatal_r, fatal_c] = OCULTO

            # Instanciamos el CSP solo para evaluar esta foto estática
            oraculo = CSPSolver(game)
            safe_moves = oraculo.solve_step()

            if safe_moves and len(safe_moves) > 0:
                # Error deductivo evitable: Había casillas seguras y la red eligió mal.
                # Castigo severo (se queda solo con el 40%)
                score = score * 0.40 
            else:
                # Decisión estocástica: El oráculo tampoco encontró jugadas 100% seguras.
                # Muerte por azar, castigo estándar (se queda con el 80%)
                score = score * 0.80

        total_score += score

    return (total_score / len(games_config),)


class EvolutionaryTrainer:
    """Entrenador Neuroevolutivo basado en DEAP optimizado para convergencia en MLP."""
    def __init__(self, hidden_layers=(16, 8), window_size=5, difficulty="BEGINNER",
                 pop_size=80, generations=60, games_per_eval=30, symmetry_mode=4,
                 cx_prob=0.7, mut_prob=0.4, tournsize=4, elite_size=4, seed_replace_ratio=0.20):
        self.hidden_layers = hidden_layers
        self.window_size = window_size
        self.difficulty = difficulty
        self.pop_size = pop_size
        self.generations = generations
        self.games_per_eval = games_per_eval
        self.symmetry_mode = symmetry_mode
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.tournsize = tournsize
        self.elite_size = elite_size
        self.seed_replace_ratio = seed_replace_ratio

        template = MLPEvolutionaryAgent(hidden_layers=hidden_layers, window_size=window_size)
        self.num_genes = template.total_pesos

        self.toolbox = base.Toolbox()
        self.toolbox.register("attr_float", random.gauss, 0.0, 0.3)
        self.toolbox.register("individuo", tools.initRepeat, creator.Individual, self.toolbox.attr_float, n=self.num_genes)
        self.toolbox.register("poblacion", tools.initRepeat, list, self.toolbox.individuo)

        # Cruza uniforme suave y mutación fina --> indpb bajo para no destruir la red entera
        self.toolbox.register("cruza", tools.cxBlend, alpha=0.2)
        self.toolbox.register("mutar", tools.mutGaussian, mu=0.0, sigma=0.15, indpb=0.02)
        self.toolbox.register("seleccion", tools.selTournament, tournsize=self.tournsize)

    def train(self):
        # 1. Configuración de la Mezcla (80% Beginner, 20% Intermediate)
        num_beg = int(self.games_per_eval * 0.8)  # Ej: 40
        num_int = self.games_per_eval - num_beg   # Ej: 10
        
        # Cuántos rotan por generación (Ej: 8 y 2)
        replace_beg = max(1, int(round(num_beg * self.seed_replace_ratio)))
        replace_int = max(1, int(round(num_int * self.seed_replace_ratio)))

        print(f"Iniciando Algoritmo Evolutivo (DEAP) | Ventana {self.window_size}x{self.window_size} | Simetría: {self.symmetry_mode}")
        print(f"Mezcla de Tableros: {num_beg} Beginner (rota {replace_beg}) | {num_int} Intermediate (rota {replace_int})")

        pop = self.toolbox.poblacion(n=self.pop_size)
        hof = tools.HallOfFame(self.elite_size)
        history = {"max_fitness": [], "avg_fitness": []}

        # 2. Bancos iniciales de semillas (Gen 1)
        current_beg_seeds = [1000 + i for i in range(num_beg)]
        next_beg_id = 1000 + num_beg

        current_int_seeds = [5000 + i for i in range(num_int)]
        next_int_id = 5000 + num_int

        with multiprocessing.Pool() as pool:
            for gen in range(1, self.generations + 1):
                
                # 3. Rotación Deslizante Independiente
                if gen > 1:
                    current_beg_seeds = current_beg_seeds[replace_beg:] + [next_beg_id + i for i in range(replace_beg)]
                    next_beg_id += replace_beg
                    
                    current_int_seeds = current_int_seeds[replace_int:] + [next_int_id + i for i in range(replace_int)]
                    next_int_id += replace_int

                # 4. Empaquetar todo en 'games_config'
                games_config = [(s, "BEGINNER") for s in current_beg_seeds] + \
                               [(s, "INTERMEDIATE") for s in current_int_seeds]

                # 5. Evaluar Población (Mandamos games_config en vez de dificultad y semillas)
                tasks = [
                    (list(ind), self.hidden_layers, self.window_size, games_config, self.symmetry_mode)
                    for ind in pop
                ]
                fitnesses = pool.map(evaluar_fitness_individual, tasks)
                
                for ind, fit in zip(pop, fitnesses):
                    ind.fitness.values = fit

                hof.clear()
                hof.update(pop)

                fits = [ind.fitness.values[0] for ind in pop]
                max_f = max(fits)
                avg_f = sum(fits) / len(pop)
                history["max_fitness"].append(max_f)
                history["avg_fitness"].append(avg_f)

                print(f"Gen {gen:02d}/{self.generations:02d} | Fit Máx: {max_f:6.2f} | Fit Medio: {avg_f:6.2f} | "
                      f"Mejor HoF: {hof[0].fitness.values[0]:6.2f}")

                if gen == self.generations:
                    break

                descendencia = self.toolbox.seleccion(pop, len(pop) - self.elite_size)
                descendencia = list(map(self.toolbox.clone, descendencia))

                for hijo1, hijo2 in zip(descendencia[::2], descendencia[1::2]):
                    if random.random() < self.cx_prob:
                        self.toolbox.cruza(hijo1, hijo2)
                        del hijo1.fitness.values
                        del hijo2.fitness.values

                for mutant in descendencia:
                    if random.random() < self.mut_prob:
                        self.toolbox.mutar(mutant)
                        del mutant.fitness.values

                elites = [self.toolbox.clone(ind) for ind in hof]
                pop[:] = descendencia + elites

            # =================================================================
            # EXAMEN FINAL: Validación cruzada de los ÉLITES (Hall of Fame)
            # =================================================================
            print(f"\nValidando los {self.elite_size} mejores élites en 200 partidas ciegas (160 Beg / 40 Int)...")
            
            # 160 Beginner nuevas y 40 Intermediate nuevas
            val_config = [(900_000 + i, "BEGINNER") for i in range(160)] + \
                         [(950_000 + i, "INTERMEDIATE") for i in range(40)]
            
            val_tasks = [
                (list(ind), self.hidden_layers, self.window_size, val_config, self.symmetry_mode)
                for ind in hof
            ]
            val_scores = pool.map(evaluar_fitness_individual, val_tasks)
            
            best_hof_idx = int(np.argmax([s[0] for s in val_scores]))
            print(f"-> Campeón seleccionado: Élite #{best_hof_idx} con Fitness en Validación = {val_scores[best_hof_idx][0]:.2f}")

        # Guardar el verdadero campeón que superó el examen de validación
        best_weights = list(hof[best_hof_idx])
        best_agent = MLPEvolutionaryAgent(
            hidden_layers=self.hidden_layers,
            window_size=self.window_size,
            weights_vector=best_weights
        )
        best_agent.symmetry_mode = self.symmetry_mode
        return best_agent, history
    
    @staticmethod
    def load(filepath="models/mlp_evolutionary_5x5.pkl"):
        """Atajo para cargar directamente el MLPEvolutionaryAgent guardado."""
        return MLPEvolutionaryAgent.load(filepath)
