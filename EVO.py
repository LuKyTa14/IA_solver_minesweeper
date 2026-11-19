import random
import pickle
import multiprocessing
import numpy as np
from deap import base, creator, tools
from src.environment.minesweeper_env import MinesweeperGame, OCULTO, LIMITE
from src.agents.mlp_backprop import MLPBackpropAgent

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
    Evalua la capacidad de la toma de decisiones de la red neuronal:
        Ignora la suerte del tamaño de la cascada inicial y premia cada clic
        sobrevivido en la frontera + el porcentaje del tablero completado + victoria.
    """
    individual_weights, hidden_layers, window_size, difficulty, seeds, symmetry_mode = args
    agent = MLPEvolutionaryAgent(
        hidden_layers=hidden_layers,
        window_size=window_size,
        weights_vector=individual_weights
    )
    agent.symmetry_mode = symmetry_mode

    total_score = 0
    for seed in seeds:
        np.random.seed(seed)
        game = MinesweeperGame(difficulty=difficulty, safe_first_neighborhood=True)
        total_seguras = (game.rows * game.cols) - game.num_mines

        while not game.game_over:
            r, c = agent.choose_move(game)
            game.play_move(r, c)

        # restamos 1 porque el 1er clic en el centro es siempre seguro
        # Si murio en el clic 2, sobrevivio 0 decisiones propias en la frontera
        decisions_survived = max(0, (game.current_move_index - 1) if not game.won else game.current_move_index)

        celdas_acertadas = total_seguras - game.moves_left
        progreso_ratio = celdas_acertadas / total_seguras

        # FITNESS ENFOCADO EN DECISIONES
        # Cada clic seguro que acerto en la frontera vale 10 puntos
        score = float(decisions_survived) * 10
        # Bono continuo por porcentaje del tablero despejado
        score += 50.0 * (progreso_ratio ** 2)
        # Bono grande por ganar la partida
        if game.won:
            score += 150.0

        total_score += score

    return (total_score / len(seeds),)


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
        # Calcular cantidad entera de tableros a rotar por generación
        num_replace = max(1, int(round(self.games_per_eval * self.seed_replace_ratio)))

        print(f"Iniciando Algoritmo Evolutivo (DEAP) | Ventana {self.window_size}x{self.window_size} | Simetría: {self.symmetry_mode}")
        print(f"Arquitectura MLP: {self.hidden_layers} -> Cromosoma de {self.num_genes} genes (pesos)")
        print(f"Población: {self.pop_size} | Generaciones: {self.generations} | Partidas/Eval: {self.games_per_eval}")
        print(f"Renovación de semillas: {num_replace}/{self.games_per_eval} por generación ({self.seed_replace_ratio:.0%})\n")

        pop = self.toolbox.poblacion(n=self.pop_size)
        hof = tools.HallOfFame(self.elite_size)
        history = {"max_fitness": [], "avg_fitness": []}

        # Banco inicial de semillas para la Generación 1
        current_seeds = [1000 + i for i in range(self.games_per_eval)]
        next_seed_id = 1000 + self.games_per_eval

        with multiprocessing.Pool() as pool:
            for gen in range(1, self.generations + 1):
                
                # A partir de la Gen 2, expulsamos las semillas más viejas y entran nuevas
                if gen > 1:
                    new_seeds = [next_seed_id + i for i in range(num_replace)]
                    current_seeds = current_seeds[num_replace:] + new_seeds
                    next_seed_id += num_replace

                # AL CAMBIAR LAS SEMILLAS: Debemos evaluar a TODA LA POBLACIÓN de nuevo.
                tasks = [
                    (list(ind), self.hidden_layers, self.window_size, self.difficulty, current_seeds, self.symmetry_mode)
                    for ind in pop
                ]
                fitnesses = pool.map(evaluar_fitness_individual, tasks)
                
                for ind, fit in zip(pop, fitnesses):
                    ind.fitness.values = fit

                # Limpiar el Salón de la Fama y actualizarlo con los puntajes de los tableros actuales
                hof.clear()
                hof.update(pop)

                # Extraer estadísticas para el gráfico
                fits = [ind.fitness.values[0] for ind in pop]
                max_f = max(fits)
                avg_f = sum(fits) / len(pop)
                history["max_fitness"].append(max_f)
                history["avg_fitness"].append(avg_f)

                print(f"Gen {gen:02d}/{self.generations:02d} | "
                      f"Fitness Máx: {max_f:6.2f} | Fitness Medio: {avg_f:6.2f} | "
                      f"Mejor HoF: {hof[0].fitness.values[0]:6.2f} | "
                      f"Semillas: [{current_seeds[0]}..{current_seeds[-1]}]")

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
            print(f"\nValidando los {self.elite_size} mejores élites históricos en 200 partidas ciegas...")
            val_seeds = [900_000 + i for i in range(200)]
            val_tasks = [
                (list(ind), self.hidden_layers, self.window_size, self.difficulty, val_seeds, self.symmetry_mode)
                for ind in hof
            ]
            val_scores = pool.map(evaluar_fitness_individual, val_tasks)
            
            # Encontrar el índice del élite que sacó mejor puntaje en el examen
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



def evaluar_fitness_individual(args):
    """
    Evalúa la capacidad de toma de decisiones de la red neuronal.
    (Versión balanceada: Elimina los picos de suerte y premia la supervivencia).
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

        while not game.game_over:
            r, c = agent.choose_move(game)
            game.play_move(r, c)

        decisions_survived = max(0, (game.current_move_index - 1) if not game.won else game.current_move_index)
        progreso_ratio = (total_seguras - game.moves_left) / total_seguras

        # 1. EL MOTOR PRINCIPAL: Trabajo duro (crecimiento constante)
        # Cada clic en la frontera suma puntos.
        score = float(decisions_survived) * 10.0  

        # 2. PROGRESO: Lineal (no al cuadrado) para evitar saltos bruscos.
        # Despejar el 100% del tablero otorga 100 puntos extra.
        score += 100.0 * progreso_ratio

        # 3. BONO DE VICTORIA: Simbólico.
        # Si ganó, ya tiene el máximo de pasos y el 100% de progreso.
        # Solo le damos una propinita para desempatar.
        if game.won:
            score += 20.0  
        else:
            # 4. PENALIZACIÓN ESTÁNDAR POR MUERTE
            # Si tocó una mina, pierde un 20% de lo que acumuló en la partida.
            # Esto desincentiva a los individuos "suicidas" que tocan al azar.
            score = score * 0.80 

        total_score += score

    return (total_score / len(games_config),)