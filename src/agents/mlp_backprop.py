import numpy as np
import pickle
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from src.environment.minesweeper_env import OCULTO, LIMITE


def relu(x):
    return np.maximum(0.0, x)

def sigmoid(x):
    x_clipped = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class MLPBackpropAgent:
    """
    Clase base del MLP. Contiene toda la logica compartida de codificacion
    de ventanas, inferencia simetrica (forward pass) y toma de decisiones en el tablero.
    """
    def __init__(self, hidden_layers=(128, 64), learning_rate=0.001, max_iter=40, window_size=5):
        self.window_size = window_size
        self.hidden_layers = hidden_layers

        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layers,       # Numero de neuronas por capa
            activation='relu',                      # Función de activación
            solver='adam',                          # Optimizador Adam para actualizar pesos
            alpha=0.0001,                           # Termino de regularización para evitar sobreajuste
            batch_size=100,                         # Tamaño de mini-batch para el correccion de pesos
            learning_rate_init=learning_rate,       # Tasa de aprendizaje inicial
            max_iter=max_iter,                      # Numero maximo de epocas de entrenamiento
            early_stopping=True,                    # Detiene el entrenamiento si no mejora en validación
            validation_fraction=0.1,                # Porcentaje de datos para validación durante el entrenamiento
            n_iter_no_change=10,                    # Numero de epocas sin mejora antes de detener el entrenamiento
            verbose=True,                           # Muestra en consola como baja el Loss epoca por epoca
            random_state=42                         # Semilla
        )
        
        self.pesos = []
        self.bias = []
        self.is_trained = False

    def procesar_windows(self, X_raw):
        """Codificación One-Hot de 9 canales por celda (Compartida por ambos agentes)."""
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)

        features = [
            (X_raw == OCULTO).astype(np.float32),
            (X_raw == LIMITE).astype(np.float32),
            (X_raw == 0).astype(np.float32),
            (X_raw == 1).astype(np.float32),
            (X_raw == 2).astype(np.float32),
            (X_raw == 3).astype(np.float32),
            (X_raw == 4).astype(np.float32),
            (X_raw == 5).astype(np.float32),
            (X_raw >= 6).astype(np.float32),
        ]
        return np.hstack(features)

    def forward(self, X_proc):
        """Forward pass unificado en NumPy puro para ambos entrenamientos."""
        activation = X_proc
        for i in range(len(self.pesos) - 1):
            activation = relu(np.dot(activation, self.pesos[i]) + self.bias[i])
        out = sigmoid(np.dot(activation, self.pesos[-1]) + self.bias[-1])
        return out.flatten()

    def predecir_mine_probabilidad(self, windows_batch):
        """
        Calcula el riesgo de mina para el lote de casillas frontera de la jugada actual:
            - symmetry_mode = 1: Evalúa cada ventana en su orientación original del tablero (Más rápido).
            - symmetry_mode = 4: Evalúa cada ventana rotándola 4 veces (0°, 90°, 180°, 270°) y promedia.
            - symmetry_mode = 8: Evalúa las 4 rotaciones + 4 espejos por ventana y promedia (Más preciso).
        """
        mode = getattr(self, "symmetry_mode", 1)

        # 1 --> Orientacion directa del tablero en la jugada actual (Sin rotar)
        if mode == 1:
            X_proc = self.procesar_windows(windows_batch)
            return self.forward(X_proc)

        n_samples = len(windows_batch)
        w = self.window_size
        grids = windows_batch.reshape(n_samples, w, w)
        total_probs = np.zeros(n_samples, dtype=np.float32)

        # 2 --> 4 rotaciones de 90 grados (0°, 90°, 180°, 270°)
        if mode == 4:
            for k in range(4):
                rot = np.rot90(grids, k=k, axes=(1, 2))
                X_rot = self.procesar_windows(rot.reshape(n_samples, -1))
                total_probs += self.forward(X_rot)
            return total_probs / 4.0

        # 3 --> 8 rotaciones simetrías del cuadrado (4 rotaciones + 4 espejos)
        for k in range(4):
            rot = np.rot90(grids, k=k, axes=(1, 2))
            X_rot = self.procesar_windows(rot.reshape(n_samples, -1))
            total_probs += self.forward(X_rot)

            flip = np.flip(rot, axis=2)
            X_flip = self.procesar_windows(flip.reshape(n_samples, -1))
            total_probs += self.forward(X_flip)

        return total_probs / 8.0

    def train_from_npz(self, train_npz, test_npz=None):
        """
        Carga el dataset .npz, entrena la red y devuelve las metricas de aprendizaje.
        --> Si no se pasa test_npz, separa automáticamente 80% train / 20% test.
        """
        print(f"Cargando datos de entrenamiento desde: {train_npz}...")
        data = np.load(train_npz)
        X_raw, y = data["X"], data["y"]

        if test_npz is not None:
            test_data = np.load(test_npz)
            X_train_raw, y_train = X_raw, y
            X_test_raw, y_test = test_data["X"], test_data["y"]
        else:
            X_train_raw, X_test_raw, y_train, y_test = train_test_split(
                X_raw, y, test_size=0.20, random_state=42, stratify=y
            )

        X_train = self.procesar_windows(X_train_raw)
        X_test = self.procesar_windows(X_test_raw)

        print(f"Muestras Train: {len(X_train)} | Muestras Test: {len(X_test)}")
        print(f"Iniciando entrenamiento del MLP {self.hidden_layers}...\n")

        self.model.fit(X_train, y_train)
        
        # Extraemos las matrices entrenadas por Scikit-Learn a nuestras listas
        self.pesos = [w.astype(np.float32) for w in self.model.coefs_]
        self.bias = [b.astype(np.float32) for b in self.model.intercepts_]
        self.is_trained = True

        train_probs = self.forward(X_train)
        test_probs = self.forward(X_test)

        train_preds = (train_probs >= 0.5).astype(int)
        test_preds = (test_probs >= 0.5).astype(int)

        metrics = {
            "train_acc": accuracy_score(y_train, train_preds),
            "test_acc": accuracy_score(y_test, test_preds),
            "train_loss": log_loss(y_train, train_probs),
            "test_loss": log_loss(y_test, test_probs),
            "test_auc": roc_auc_score(y_test, test_probs),
            "loss_curve": self.model.loss_curve_
        }

        print("\n=== RESULTADOS DEL ENTRENAMIENTO (ESTÁTICO) ===")
        print(f"Accuracy Train: {metrics['train_acc']:.2%} | Accuracy Test: {metrics['test_acc']:.2%}")
        print(f"Log-Loss Train: {metrics['train_loss']:.4f} | Log-Loss Test: {metrics['test_loss']:.4f}")
        print(f"ROC-AUC Score (Capacidad de ordenar riesgo): {metrics['test_auc']:.4f}")
        return metrics

    def choose_move(self, game):
        """
        Elige la jugada en una partida:
        1. Extrae todas las celdas frontera.
        2. Pasa sus ventanas 5x5 por la red neuronal.
        3. Elige la celda con MENOR probabilidad de ser mina.
        """
        if game.current_move_index == 0:
            return (game.rows // 2, game.cols // 2)

        frontera = game.get_frontier_cells()
        if not frontera:
            frontera = [
                (r, c) for r in range(game.rows) for c in range(game.cols)
                if game.my_board[r, c] == OCULTO
            ]

        # Extraer las ventanas de todas las casillas candidatas de una sola vez --> en lote
        windows = np.array([
            game.extract_window(r, c, window_size=self.window_size)
            for (r, c) in frontera
        ], dtype=np.float32)

        # predice el riesgo de mina (0 a 1) para cada casilla frontera
        riesgos = self.predecir_mine_probabilidad(windows)

        # elige la casilla con el menor riesgo predicho
        best_idx = int(np.argmin(riesgos))
        return frontera[best_idx]


    def save(self, filepath="models/mlp_agent.pkl"):
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
        print(f"Modelo guardado en: {filepath}")

    @staticmethod
    def load(filepath="models/mlp_agent.pkl"):
        with open(filepath, "rb") as f:
            return pickle.load(f)