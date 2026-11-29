"""Parámetros globales y configuración reproducible del proyecto."""

from pathlib import Path

# Rutas del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

# Semilla fija para garantizar reproducibilidad exacta
SEED = 2026

# Parámetros del modelo de tráfico (Parte 1)
T_TOTAL = 600.0          # Ventana de observación en segundos (10 minutos)
DT = 0.1                 # Paso de discretización de Euler-Maruyama (s)
N_STEPS = int(round(T_TOTAL / DT))  # 6000 pasos (6001 puntos en [0, 600])

THETA = 1.0 / 60.0       # Tasa de reversión a la media (s^-1)
SIGMA = 0.04             # Intensidad del ruido / volatilidad (s^-1/2)
VAR_STATIONARY = (SIGMA ** 2) / (2.0 * THETA)  # Varianza estacionaria teórica = 0.048

# Parámetros de verificación de Parte 1
N_PART1_PATHS = 1000
T_CHECK_POINTS = (300.0, 600.0)
N_PLOT_PATHS = 5

# Parámetros de Parte 2 (Validación de Monte Carlo y saturación del servidor)
MC_VAL_THRESHOLD = 0.2
MC_VAL_NS = (10, 100, 1_000, 10_000, 100_000)
Z_95 = 1.96

REPLICA_CAPACITY = 10.0  # Capacidad máxima por réplica (peticiones/s)
SATURATION_RATIO = 0.80  # Umbral de saturación (80 % de uso -> 8 peticiones/s por réplica)
REPLICAS_RANGE = (2, 3, 4, 5, 6, 7)
N_SATURATION_PATHS = 1000
SATURATION_PROB_LIMIT = 0.05
