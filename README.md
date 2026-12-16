# IA Solver Minesweeper

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-MLP-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![DEAP](https://img.shields.io/badge/DEAP-Neuroevolution-4CAF50?style=flat)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat)

Agente autónomo basado en **Redes Neuronales Artificiales** con percepción local (*Sliding Window Play*) para resolver el juego del Buscaminas bajo incertidumbre, contrastando **Aprendizaje Supervisado (MLP)** frente a **Neuroevolución (Algoritmos Genéticos)**.

> 📄 **Informe técnico completo:** [`IA_Buscaminas.pdf`](./IA_Buscaminas.pdf)  
> 🎓 **Autores:** Lucas Fanchin & Joaquín Ferreiro — *Facultad de Ingeniería y Ciencias Hídricas (FICH - UNL), Santa Fe, Argentina.*

---

## 🎯 El Problema y la Propuesta

El Buscaminas es un problema **NP-completo** con información incompleta. Los solucionadores deterministas basados en Satisfacción de Restricciones (**CSP**) logran deducciones óptimas, pero sufren una explosión combinatoria $\mathcal{O}(2^N)$ al crecer la frontera de descubrimiento.

En este proyecto se aborda el problema mediante **campos receptivos locales**:
- En cada turno, el agente extrae una ventana deslizante ($3\times 3$, $5\times 5$ o $7\times 7$) centrada en cada celda frontera.
- La matriz se transforma mediante **codificación de 9 canales** (pistas numéricas, celdas ocultas y *padding* de bordes).
- La red realiza una **regresión continua** que estima el riesgo de mina $p \in [0, 1]$ y descubre la celda de menor riesgo (sin uso de banderas para evitar bloqueos por falsos positivos).
- Se aplica **Invarianza Espacial (TTA)**: cada ventana se evalúa en sus **8 simetrías** (4 rotaciones y sus reflexiones) promediando la predicción.
- **Ventaja clave:** el costo de inferencia por celda es constante $\mathcal{O}(1)$ respecto al tamaño total del tablero.

---

## 🧠 Enfoques Implementados

### 1. Algoritmo Determinista (CSP-Solver)
Motor de simulación propio en Python (POO, sin interfaz gráfica) acoplado a un solucionador CSP que jugó **11.000 partidas** (5.000 Principiante, 5.000 Intermedio y 1.000 Experto) para generar los datasets etiquetados:
- **Ventana $3\times 3$:** `3.016.925` muestras
- **Ventana $5\times 5$:** `5.103.908` muestras
- **Ventana $7\times 7$:** `7.140.643` muestras

### 2. Perceptrón Multicapa Supervisado (MLP)
- Implementado con `scikit-learn` (`ReLU`, optimizador `Adam`, pérdida *Binary Cross-Entropy*, validación 80/20 y *Early Stopping*).
- Arquitecturas: `(64, 32)` para $3\times 3$ y `(128, 64)` para $5\times 5$ y $7\times 7$.

### 3. Agente Neuroevolutivo (Algoritmo Genético)
- Implementado con `DEAP` usando **genotipo continuo** (pesos y sesgos aplanados en un vector de flotantes) sobre redes de capa oculta única (16 neuronas en $3\times 3$; 24 en $5\times 5$ y $7\times 7$).
- Población de 120 individuos, 150 generaciones, torneo de 4, elitismo de 6 y rotación del 20% de los tableros por generación para evitar memorización.
- **Función de Fitness con Juez Lógico:** al detonar una mina, se invoca al CSP únicamente en ese instante final para distinguir entre un **error deductivo evitable** (penalización del 60%) y una **muerte por azar** (penalización del 20%).

---

## 📊 Resultados Principales (Jugando en Vivo)

Evaluación sobre **1.000 partidas en Principiante**, **500 en Intermedio** y **250 en Experto**:

| Agente / Ventana | Win Rate Principiante | Win Rate Intermedio | Win Rate Experto | Progreso en Derrota (Experto) |
| :--- | :---: | :---: | :---: | :---: |
| **MLP $3\times 3$** | 14.90% | 0.00% | 0.00% | 17.65% |
| **MLP $5\times 5$** | 51.90% | 1.00% | 0.00% | 25.83% |
| **MLP $7\times 7$** | **91.80%** | **62.60%** | **4.00%** | **73.13%** *(138.8 pasos)* |
| **Genético $3\times 3$** | 4.80% | 0.00% | 0.00% | 18.28% |
| **Genético $5\times 5$** | **9.40%** | 0.00% | 0.00% | **19.09%** *(12.5 pasos)* |
| **Genético $7\times 7$** | 7.30% | 0.00% | 0.00% | 15.57% |

### Conclusiones clave
- **Amplitud del campo receptivo:** En el MLP, escalar de $5\times 5$ a $7\times 7$ resultó determinante para capturar restricciones cruzadas entre pistas, elevando la tasa de victoria en Intermedio del **1.00% al 62.60%**.
- **Sobredimensionalidad sin gradiente:** En el enfoque neuroevolutivo, ampliar a $7\times 7$ degradó el rendimiento (de 9.40% a 7.30%) al volver inabarcable el espacio de búsqueda del cromosoma sin guía de gradiente.

---

## 📁 Estructura del Repositorio

```text
IA_solver_minesweeper/
├── data/                    # Datasets generados por el CSP-Solver
├── models/                  # Modelos entrenados (.pkl)
├── src/                     # Código fuente modular (entorno, solvers y agentes)
├── main_generate_data.py    # Generación de datasets de ventanas usando el CSP
├── mezclar_dataset.py       # Unificación y balanceo de datasets entre dificultades
├── main_train_mlp.py        # Entrenamiento y evaluación en vivo de modelos MLP
├── main_train_evo.py        # Entrenamiento y evaluación del agente neuroevolutivo
├── EVO.py                   # Lógica/pruebas del algoritmo evolutivo (DEAP)
├── requirements.txt         # Dependencias del proyecto
├── IA_Buscaminas.pdf        # Informe académico final
└── Etapa2-Propuesta.pdf     # Propuesta inicial del proyecto
