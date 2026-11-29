"""Parte 1: Modelado del tráfico como proceso de difusión (Ornstein-Uhlenbeck).

Implementa la curva base determinista m(t), la discretización de Euler-Maruyama
para el ruido X(t) de Ornstein-Uhlenbeck, la verificación de la varianza
estacionaria y la generación de la Figura 1.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    DT,
    FIGURES_DIR,
    N_PART1_PATHS,
    N_PLOT_PATHS,
    N_STEPS,
    RESULTS_DIR,
    SEED,
    SIGMA,
    T_CHECK_POINTS,
    T_TOTAL,
    THETA,
    VAR_STATIONARY,
)


def time_grid(t_total: float = T_TOTAL, dt: float = DT) -> np.ndarray:
    """Devuelve la malla uniforme de tiempos t_k = k * dt en [0, t_total]."""
    n_steps = int(round(t_total / dt))
    return np.linspace(0.0, t_total, n_steps + 1)


def base_rate(t: np.ndarray | float) -> np.ndarray | float:
    """Curva base de tráfico m(t) en peticiones por segundo.

    m(t) = 8 + 17 * exp(-((t - 180) / 120)^2), para 0 <= t <= 600 s.
    """
    return 8.0 + 17.0 * np.exp(-(((t - 180.0) / 120.0) ** 2))


def simulate_ou_paths(
    n_paths: int,
    rng: np.random.Generator,
    t_total: float = T_TOTAL,
    dt: float = DT,
    theta: float = THETA,
    sigma: float = SIGMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Simula n_paths trayectorias independientes de X(t) por Euler-Maruyama.

    Esquema discreto:
        X_{k+1} = X_k - theta * X_k * dt + sigma * sqrt(dt) * Z_k,  Z_k ~ N(0, 1)
    con condición inicial estacionaria X_0 ~ N(0, sigma^2 / (2 * theta)).

    Returns:
        t: arreglo 1D de tiempos con forma (n_steps + 1,).
        x: arreglo 2D de trayectorias con forma (n_paths, n_steps + 1).
    """
    t = time_grid(t_total=t_total, dt=dt)
    n_steps = len(t) - 1

    x = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    std_stationary = np.sqrt((sigma ** 2) / (2.0 * theta))
    x[:, 0] = rng.normal(loc=0.0, scale=std_stationary, size=n_paths)

    drift_factor = 1.0 - theta * dt
    diffusion_scale = sigma * np.sqrt(dt)

    for k in range(n_steps):
        z_k = rng.standard_normal(size=n_paths)
        x[:, k + 1] = drift_factor * x[:, k] + diffusion_scale * z_k

    return t, x


def traffic_rate_from_ou(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Calcula la tasa de peticiones lambda(t) = m(t) * exp(X(t))."""
    m_t = base_rate(t)
    return m_t * np.exp(x)


def verify_stationary_variance(
    t: np.ndarray,
    x: np.ndarray,
    check_times: tuple[float, ...] = T_CHECK_POINTS,
    theta: float = THETA,
    sigma: float = SIGMA,
) -> dict:
    """Compara la varianza muestral entre trayectorias contra sigma^2 / (2 * theta)."""
    n_paths = x.shape[0]
    theoretical_var = (sigma ** 2) / (2.0 * theta)
    expected_rel_error = float(np.sqrt(2.0 / n_paths))

    checks = {}
    for target_t in check_times:
        idx = int(round(target_t / (t[1] - t[0])))
        sample_mean = float(np.mean(x[:, idx]))
        sample_var = float(np.var(x[:, idx], ddof=1))
        abs_error = abs(sample_var - theoretical_var)
        rel_error = abs_error / theoretical_var
        checks[f"t={int(target_t)}s"] = {
            "time_s": float(t[idx]),
            "sample_mean": sample_mean,
            "sample_variance": sample_var,
            "abs_error": abs_error,
            "rel_error": rel_error,
            "rel_error_pct": 100.0 * rel_error,
            "ratio_to_expected": rel_error / expected_rel_error,
        }

    return {
        "n_paths": n_paths,
        "dt_s": float(t[1] - t[0]),
        "theta_s_inv": theta,
        "sigma": sigma,
        "theoretical_variance": theoretical_var,
        "expected_rel_error": expected_rel_error,
        "expected_rel_error_pct": 100.0 * expected_rel_error,
        "checks": checks,
    }


def plot_sample_trajectories(
    t: np.ndarray,
    lam: np.ndarray,
    n_show: int = N_PLOT_PATHS,
    output_dir: Path = FIGURES_DIR,
) -> tuple[Path, Path]:
    """Genera la Figura 1: cinco trayectorias de lambda(t) sobre la curva base m(t)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    m_t = base_rate(t)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i in range(n_show):
        ax.plot(
            t,
            lam[i],
            color=colors[i % len(colors)],
            linewidth=0.95,
            alpha=0.82,
            label=f"Trayectoria {i + 1}",
        )

    ax.plot(
        t,
        m_t,
        color="black",
        linewidth=2.0,
        linestyle="--",
        label=r"Curva base $m(t)$",
        zorder=10,
    )

    ax.set_xlabel("Tiempo $t$ (s)")
    ax.set_ylabel(r"Tasa de peticiones $\lambda(t)$ (peticiones/s)")
    ax.set_xlim(0.0, float(t[-1]))
    ax.set_ylim(0.0, max(float(np.max(lam[:n_show])) * 1.08, 42.0))
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)
    fig.tight_layout()

    pdf_path = output_dir / "fig1_trayectorias_trafico.pdf"
    png_path = output_dir / "fig1_trayectorias_trafico.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def run_part1(seed: int = SEED, save_outputs: bool = True) -> dict:
    """Ejecuta íntegramente la Parte 1 y devuelve los resultados numéricos."""
    rng = np.random.default_rng(seed)
    t, x = simulate_ou_paths(n_paths=N_PART1_PATHS, rng=rng)
    lam = traffic_rate_from_ou(t, x)

    var_report = verify_stationary_variance(t, x)

    # Estadísticos útiles de las 5 trayectorias mostradas (para descripción)
    peak_5 = float(np.max(lam[:N_PLOT_PATHS]))
    var_report["plot_5_max_rate_req_s"] = peak_5

    if save_outputs:
        pdf_path, png_path = plot_sample_trajectories(t, lam, n_show=N_PLOT_PATHS)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "part1_results.json"
        with out_json.open("w", encoding="utf-8") as fh:
            json.dump(var_report, fh, indent=2, ensure_ascii=False)
        var_report["figure_pdf"] = str(pdf_path)
        var_report["figure_png"] = str(png_path)

    return var_report


if __name__ == "__main__":
    results = run_part1()
    print("=== PARTE 1: VERIFICACIÓN DE VARIANZA ESTACIONARIA ===")
    print(f"Trayectorias N = {results['n_paths']}, dt = {results['dt_s']} s")
    print(f"Varianza estacionaria teórica sigma^2/(2*theta) = {results['theoretical_variance']:.6f}")
    print(
        f"Error relativo esperado sqrt(2/N) = {results['expected_rel_error']:.6f} "
        f"({results['expected_rel_error_pct']:.2f} %)"
    )
    for label, stats in results["checks"].items():
        print(
            f"  {label}: var_muestral = {stats['sample_variance']:.6f}, "
            f"media = {stats['sample_mean']:+.6f}, "
            f"error_rel = {stats['rel_error']:.6f} ({stats['rel_error_pct']:.2f} %)"
        )
    print(f"Pico máximo en las 5 trayectorias graficadas: {results['plot_5_max_rate_req_s']:.2f} peticiones/s")
    print(f"Figura 1 guardada en: {results['figure_pdf']}")
