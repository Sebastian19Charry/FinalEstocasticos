"""Parte 2: Validación de Monte Carlo y análisis de saturación del servidor.

Implementa:
1. Validación de Monte Carlo para P(X(600) > 0.2) usando 10^5 simulaciones
   de Euler-Maruyama frente al valor exacto de la distribución estacionaria
   normal, con intervalos de Wilson (ec. 4) y Figura 2 en escala log-log.
2. Simulación de saturación del servidor para c = 2, ..., 7 réplicas (N = 1000)
   reportando probabilidad de saturación (IC Wilson 95 %), tiempo en saturación
   y peticiones excedentes (IC normal 95 %, ec. 3), decisión del número óptimo
   de réplicas y comparación con el criterio determinista.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from .config import (
    DT,
    FIGURES_DIR,
    MC_VAL_NS,
    MC_VAL_THRESHOLD,
    N_SATURATION_PATHS,
    REPLICA_CAPACITY,
    REPLICAS_RANGE,
    RESULTS_DIR,
    SATURATION_PROB_LIMIT,
    SATURATION_RATIO,
    SEED,
    SIGMA,
    T_TOTAL,
    THETA,
    VAR_STATIONARY,
    Z_95,
)
from .diffusion import base_rate, simulate_ou_paths, traffic_rate_from_ou


def wilson_interval(p_hat: float, n: int, z: float = Z_95) -> tuple[float, float, float]:
    """Calcula el intervalo de confianza de Wilson (ec. 4) para una proporción.

    Returns:
        (lower, upper, half_width)
    """
    z2 = z ** 2
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * (n ** 2)))) / denom
    return center - half_width, center + half_width, half_width


def normal_mean_ci(samples: np.ndarray, z: float = Z_95) -> dict:
    """Calcula media muestral e IC normal del 95 % (ec. 3): x_bar +- z * s / sqrt(N)."""
    n = len(samples)
    mean_val = float(np.mean(samples))
    std_val = float(np.std(samples, ddof=1))
    half_width = float(z * std_val / math.sqrt(n))
    return {
        "mean": mean_val,
        "std": std_val,
        "half_width": half_width,
        "ci_low": mean_val - half_width,
        "ci_high": mean_val + half_width,
    }


def simulate_ou_terminal_values(
    n_samples: int,
    rng: np.random.Generator,
    t_total: float = T_TOTAL,
    dt: float = DT,
    theta: float = THETA,
    sigma: float = SIGMA,
) -> np.ndarray:
    """Simula n_samples valores de X(t_total) por Euler-Maruyama en memoria O(n_samples).

    Evita almacenar la matriz completa (n_samples x 6001) actualizando el vector
    de estado paso a paso, lo que permite simular N = 10^5 con bajo uso de RAM.
    """
    n_steps = int(round(t_total / dt))
    std_stationary = math.sqrt((sigma ** 2) / (2.0 * theta))
    x = rng.normal(loc=0.0, scale=std_stationary, size=n_samples)

    drift_factor = 1.0 - theta * dt
    diffusion_scale = sigma * math.sqrt(dt)

    for _ in range(n_steps):
        x = drift_factor * x + diffusion_scale * rng.standard_normal(size=n_samples)

    return x


def run_mc_validation(
    rng: np.random.Generator,
    threshold: float = MC_VAL_THRESHOLD,
    ns: tuple[int, ...] = MC_VAL_NS,
) -> dict:
    """Valida Monte Carlo estimando P(X(600) > 0.2) con muestras anidadas hasta 10^5."""
    n_max = max(ns)
    x_terminal = simulate_ou_terminal_values(n_samples=n_max, rng=rng)

    std_exact = math.sqrt(VAR_STATIONARY)
    p_exact = float(norm.sf(threshold / std_exact))

    indicators = (x_terminal > threshold).astype(np.float64)
    records = []
    for n in ns:
        p_hat = float(np.mean(indicators[:n]))
        ci_low, ci_high, half_width = wilson_interval(p_hat, n, z=Z_95)
        abs_error = abs(p_hat - p_exact)
        contains_exact = bool(ci_low <= p_exact <= ci_high)
        records.append(
            {
                "N": n,
                "p_hat": p_hat,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "half_width": half_width,
                "abs_error": abs_error,
                "contains_exact": contains_exact,
            }
        )

    # Pendientes empíricas en escala log-log (log10(y) = slope * log10(N) + intercept)
    log_n = np.log10(np.array([r["N"] for r in records], dtype=np.float64))
    log_hw = np.log10(np.array([r["half_width"] for r in records], dtype=np.float64))
    slope_hw = float(np.polyfit(log_n, log_hw, 1)[0])

    # Para el error absoluto solo incluimos puntos con error > 0
    valid_err = [(r["N"], r["abs_error"]) for r in records if r["abs_error"] > 0]
    slope_err = float(
        np.polyfit(
            np.log10(np.array([v[0] for v in valid_err], dtype=np.float64)),
            np.log10(np.array([v[1] for v in valid_err], dtype=np.float64)),
            1,
        )[0]
    )

    return {
        "threshold": threshold,
        "p_exact": p_exact,
        "z_95": Z_95,
        "records": records,
        "slope_half_width_loglog": slope_hw,
        "slope_abs_error_loglog": slope_err,
        "all_intervals_cover_exact": all(r["contains_exact"] for r in records),
    }


def plot_mc_validation(
    validation: dict,
    output_dir: Path = FIGURES_DIR,
) -> tuple[Path, Path]:
    """Genera la Figura 2: convergencia Monte Carlo en escala log-log."""
    output_dir.mkdir(parents=True, exist_ok=True)

    records = validation["records"]
    ns = np.array([r["N"] for r in records], dtype=np.float64)
    abs_err = np.array([r["abs_error"] for r in records], dtype=np.float64)
    half_w = np.array([r["half_width"] for r in records], dtype=np.float64)
    p_exact = validation["p_exact"]

    # Recta de referencia teórica proporcional a 1/sqrt(N): z * sqrt(p*(1-p)/N)
    ref_line = Z_95 * np.sqrt(p_exact * (1.0 - p_exact) / ns)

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

    ax.loglog(
        ns,
        half_w,
        marker="s",
        markersize=5.5,
        linewidth=1.6,
        color="#1f77b4",
        label=f"Semiamplitud IC Wilson (pendiente = {validation['slope_half_width_loglog']:.2f})",
    )
    ax.loglog(
        ns,
        abs_err,
        marker="o",
        markersize=5.5,
        linewidth=1.5,
        color="#d62728",
        label=r"Error absoluto $|\hat{p}_N - p|$",
    )
    ax.loglog(
        ns,
        ref_line,
        linestyle="--",
        linewidth=1.4,
        color="black",
        label=r"Referencia $\propto N^{-1/2}$ (pendiente $= -0.50$)",
    )

    ax.set_xlabel(r"Número de simulaciones $N$ (adimensional)")
    ax.set_ylabel("Magnitud del error / semiamplitud (probabilidad)")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    fig.tight_layout()

    pdf_path = output_dir / "fig2_validacion_montecarlo.pdf"
    png_path = output_dir / "fig2_validacion_montecarlo.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def run_server_saturation(
    rng: np.random.Generator,
    replicas_range: tuple[int, ...] = REPLICAS_RANGE,
    n_paths: int = N_SATURATION_PATHS,
) -> dict:
    """Evalúa métricas de saturación para c = 2, ..., 7 usando números aleatorios comunes.

    Se generan N = 1000 trayectorias independientes de tráfico lambda(t) y se evalúan
    todos los niveles de capacidad 8c sobre el mismo conjunto de realizaciones (Common
    Random Numbers), reduciendo la varianza en la comparación entre escenarios.
    """
    t, x = simulate_ou_paths(n_paths=n_paths, rng=rng)
    lam = traffic_rate_from_ou(t, x)
    dt = float(t[1] - t[0])

    # Estadísticos del pico de tráfico (referencia útil para interpretación)
    peak_per_path = np.max(lam, axis=1)
    m_peak = float(np.max(base_rate(t)))
    threshold_per_replica = REPLICA_CAPACITY * SATURATION_RATIO  # 8.0 peticiones/s
    deterministic_c = int(math.ceil(m_peak / threshold_per_replica))

    metrics_by_c = []
    for c in replicas_range:
        threshold = threshold_per_replica * c

        # 1. Evento de saturación en algún instante de [0, 600]
        saturated_mask = lam > threshold
        ever_saturated = np.any(saturated_mask, axis=1).astype(np.float64)
        p_hat = float(np.mean(ever_saturated))
        w_low, w_high, w_hw = wilson_interval(p_hat, n_paths, z=Z_95)

        # 2. Tiempo total en saturación (s): integral de I(lambda(t) > 8c) dt
        sat_time = np.trapezoid(saturated_mask.astype(np.float64), dx=dt, axis=1)
        time_stats = normal_mean_ci(sat_time, z=Z_95)

        # 3. Peticiones por encima del umbral: integral de (lambda(t) - 8c)^+ dt
        excess_rate = np.maximum(lam - threshold, 0.0)
        excess_reqs = np.trapezoid(excess_rate, dx=dt, axis=1)
        excess_stats = normal_mean_ci(excess_reqs, z=Z_95)

        metrics_by_c.append(
            {
                "c": c,
                "threshold_req_s": threshold,
                "saturation_prob": {
                    "p_hat": p_hat,
                    "ci_low": w_low,
                    "ci_high": w_high,
                    "half_width": w_hw,
                    "meets_5pct_upper": bool(w_high < SATURATION_PROB_LIMIT),
                },
                "saturation_time_s": time_stats,
                "excess_requests": excess_stats,
            }
        )

    recommended = next(
        (row["c"] for row in metrics_by_c if row["saturation_prob"]["meets_5pct_upper"]),
        None,
    )

    return {
        "n_paths": n_paths,
        "dt_s": dt,
        "threshold_per_replica_req_s": threshold_per_replica,
        "m_peak_req_s": m_peak,
        "deterministic_replicas": deterministic_c,
        "recommended_replicas": recommended,
        "simulated_peak_summary": {
            "mean_peak_req_s": float(np.mean(peak_per_path)),
            "p95_peak_req_s": float(np.percentile(peak_per_path, 95)),
            "max_peak_req_s": float(np.max(peak_per_path)),
        },
        "metrics_by_c": metrics_by_c,
    }


def run_part2(seed: int = SEED, save_outputs: bool = True) -> dict:
    """Ejecuta íntegramente la Parte 2 (validación MC + saturación del servidor)."""
    # Semillas derivadas independientes y reproducibles a partir de SEED
    ss = np.random.SeedSequence(seed)
    child_val, child_sat = ss.spawn(2)
    rng_val = np.random.default_rng(child_val)
    rng_sat = np.random.default_rng(child_sat)

    validation = run_mc_validation(rng=rng_val)
    saturation = run_server_saturation(rng=rng_sat)

    output = {
        "seed": seed,
        "validation": validation,
        "saturation": saturation,
    }

    if save_outputs:
        pdf_path, png_path = plot_mc_validation(validation)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "part2_results.json"
        with out_json.open("w", encoding="utf-8") as fh:
            json.dump(output, fh, indent=2, ensure_ascii=False)
        output["figure_pdf"] = str(pdf_path)
        output["figure_png"] = str(png_path)

    return output


if __name__ == "__main__":
    res = run_part2()
    val = res["validation"]
    sat = res["saturation"]

    print("=== PARTE 2A: VALIDACIÓN DE MONTE CARLO P(X(600) > 0.2) ===")
    print(f"Valor exacto p = {val['p_exact']:.6f}")
    print(
        f"Pendiente log-log semiamplitud = {val['slope_half_width_loglog']:.4f}, "
        f"error absoluto = {val['slope_abs_error_loglog']:.4f}"
    )
    print(f"¿p dentro del IC Wilson para todo N?: {val['all_intervals_cover_exact']}")
    for r in val["records"]:
        print(
            f"  N={r['N']:6d}: p_hat={r['p_hat']:.6f}, "
            f"IC95=[{r['ci_low']:.6f}, {r['ci_high']:.6f}], "
            f"semiamplitud={r['half_width']:.6f}, |err|={r['abs_error']:.6f}, "
            f"cubre={r['contains_exact']}"
        )

    print("\n=== PARTE 2B: SATURACIÓN DEL SERVIDOR (N = 1000) ===")
    print(
        f"Pico determinista m(180) = {sat['m_peak_req_s']:.2f} pet/s -> "
        f"c_determinista = {sat['deterministic_replicas']} réplicas"
    )
    print(
        f"Réplicas recomendadas (extremo sup. Wilson < 5 %): "
        f"c = {sat['recommended_replicas']}"
    )
    print(
        f"Resumen picos simulados: media={sat['simulated_peak_summary']['mean_peak_req_s']:.2f}, "
        f"P95={sat['simulated_peak_summary']['p95_peak_req_s']:.2f}, "
        f"max={sat['simulated_peak_summary']['max_peak_req_s']:.2f} pet/s"
    )
    print(
        f"{'c':>2} | {'Umbral':>7} | {'p_hat [IC Wilson 95%]':>26} | "
        f"{'Tiempo sat. (s) [IC 95%]':>26} | {'Pet. excedentes [IC 95%]':>28}"
    )
    print("-" * 100)
    for row in sat["metrics_by_c"]:
        sp = row["saturation_prob"]
        st = row["saturation_time_s"]
        ex = row["excess_requests"]
        t_fmt = f"{st['mean']:6.4f} +- {st['half_width']:6.4f} s" if st["mean"] < 0.05 else f"{st['mean']:6.2f} +- {st['half_width']:5.2f} s"
        e_fmt = f"{ex['mean']:7.4f} +- {ex['half_width']:6.4f} pet." if ex["mean"] < 0.05 else f"{ex['mean']:7.2f} +- {ex['half_width']:6.2f} pet."
        print(
            f"{row['c']:>2d} | {row['threshold_req_s']:5.1f}/s | "
            f"{sp['p_hat']*100:5.2f}% [{sp['ci_low']*100:5.2f}%, {sp['ci_high']*100:5.2f}%] | "
            f"{t_fmt:>26} | {e_fmt:>28}"
        )
    print(f"\nFigura 2 guardada en: {res['figure_pdf']}")
