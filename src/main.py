"""Script principal reproducible del proyecto final de Procesos Estocásticos.

Ejecuta secuencialmente la Parte 1 (proceso de difusión de Ornstein-Uhlenbeck)
y la Parte 2 (validación de Monte Carlo y análisis de saturación del servidor),
generando las dos figuras finales y los archivos JSON con todos los resultados.
"""

from __future__ import annotations

import time

from .config import SEED
from .diffusion import run_part1
from .monte_carlo import run_part2


def main(seed: int = SEED) -> tuple[dict, dict]:
    """Ejecuta todo el flujo de simulación con semilla fija."""
    t0 = time.perf_counter()

    print(f"Ejecutando simulación completa con semilla fija SEED = {seed}\n")

    part1 = run_part1(seed=seed, save_outputs=True)
    print("=== PARTE 1: PROCESO DE DIFUSIÓN (EULER-MARUYAMA) ===")
    print(f"Varianza estacionaria teórica sigma^2/(2*theta) = {part1['theoretical_variance']:.6f}")
    print(
        f"Error relativo esperado sqrt(2/N) = {part1['expected_rel_error']:.6f} "
        f"({part1['expected_rel_error_pct']:.2f} %)"
    )
    for label, stats in part1["checks"].items():
        print(
            f"  {label}: var_muestral = {stats['sample_variance']:.6f}, "
            f"error_rel = {stats['rel_error_pct']:.2f} %"
        )
    print(f"Figura 1: {part1['figure_pdf']}\n")

    part2 = run_part2(seed=seed, save_outputs=True)
    val = part2["validation"]
    sat = part2["saturation"]

    print("=== PARTE 2A: VALIDACIÓN DE MONTE CARLO P(X(600) > 0.2) ===")
    print(f"Valor exacto p = {val['p_exact']:.6f}")
    print(
        f"Pendiente log-log semiamplitud = {val['slope_half_width_loglog']:.4f} | "
        f"¿p dentro del IC para todo N?: {val['all_intervals_cover_exact']}"
    )
    for r in val["records"]:
        print(
            f"  N={r['N']:6d}: p_hat={r['p_hat']:.6f}, "
            f"IC95=[{r['ci_low']:.6f}, {r['ci_high']:.6f}], "
            f"semiamplitud={r['half_width']:.6f}, |err|={r['abs_error']:.6f}"
        )

    print("\n=== PARTE 2B: SATURACIÓN DEL SERVIDOR (N = 1000) ===")
    print(
        f"Análisis determinista (m_max = {sat['m_peak_req_s']:.1f} pet/s): "
        f"c = {sat['deterministic_replicas']} réplicas"
    )
    print(
        f"Decisión estocástica (extremo superior IC Wilson < 5 %): "
        f"c = {sat['recommended_replicas']} réplicas\n"
    )
    print(
        f"{'c':>2} | {'Umbral':>7} | {'P(sat) [IC Wilson 95 %]':>26} | "
        f"{'Tiempo sat. (s)':>19} | {'Pet. excedentes':>21}"
    )
    print("-" * 88)
    for row in sat["metrics_by_c"]:
        sp = row["saturation_prob"]
        st = row["saturation_time_s"]
        ex = row["excess_requests"]
        t_fmt = f"{st['mean']:6.4f} +- {st['half_width']:6.4f} s" if st["mean"] < 0.05 else f"{st['mean']:6.2f} +- {st['half_width']:5.2f} s"
        e_fmt = f"{ex['mean']:7.4f} +- {ex['half_width']:6.4f}" if ex["mean"] < 0.05 else f"{ex['mean']:7.2f} +- {ex['half_width']:6.2f}"
        print(
            f"{row['c']:>2d} | {row['threshold_req_s']:5.1f}/s | "
            f"{sp['p_hat']*100:5.2f}% [{sp['ci_low']*100:5.2f}%, {sp['ci_high']*100:5.2f}%] | "
            f"{t_fmt:>21} | {e_fmt:>21}"
        )
    print(f"\nFigura 2: {part2['figure_pdf']}")

    elapsed = time.perf_counter() - t0
    print(f"\nSimulación completada sin errores en {elapsed:.2f} s.")
    return part1, part2


if __name__ == "__main__":
    main()
