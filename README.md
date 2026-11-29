# Simulación de la carga de un servidor web: Proceso de difusión y Monte Carlo

Proyecto final de **Procesos Estocásticos**. El objetivo es determinar el número mínimo de réplicas $c$ necesarias para el portal de inscripciones universitario durante los primeros $10\text{ minutos}$ ($0 \le t \le 600\text{ s}$) posteriores a la apertura de matrículas, garantizando que la probabilidad de saturación en algún instante de la ventana sea menor del $5\,\%$.

## Estructura del repositorio

```text
FinalEstocasticos/
├── src/
│   ├── __init__.py
│   ├── config.py           # Parámetros del modelo y semilla fija (SEED = 2026)
│   ├── diffusion.py        # Parte 1: curva base m(t), Euler-Maruyama, varianza y Figura 1
│   ├── monte_carlo.py      # Parte 2: validación MC, saturación del servidor y Figura 2
│   └── main.py             # Ejecución reproducible de todo el flujo
├── figures/                # Figuras vectoriales (.pdf) y raster (.png) generadas
├── results/                # Resultados numéricos exactos en formato JSON
├── report/                 # (Parte 3) Reporte formal en LaTeX (máx. 2 páginas)
├── demo_video.ipynb        # (Parte 4) Notebook complementario para el video
├── requirements.txt
└── README.md
```

## Requisitos y ejecución reproducible

```bash
pip install -r requirements.txt
python -m src.main
```

Para ejecutar cada parte por separado:

```bash
python -m src.diffusion     # Solo Parte 1
python -m src.monte_carlo   # Solo Parte 2
```

La simulación completa usa semilla fija (`SEED = 2026`), se ejecuta sin errores en ~11 segundos y reproduce exactamente las cifras y figuras reportadas en `results/` y `figures/`.

---

## Paso a paso del desarrollo

### Parte 1 — El tráfico como proceso de difusión (Euler–Maruyama) — ✅ Completada
1. **Modelado de la tasa de peticiones**: se definió la curva base determinista
   $$m(t) = 8 + 17 \exp\!\left[-\left(\frac{t - 180}{120}\right)^2\right], \quad 0 \le t \le 600\text{ s}$$
   modulada por un ruido multiplicativo exponencial $\lambda(t) = m(t)e^{X(t)}$, donde $X(t)$ sigue un proceso de Ornstein–Uhlenbeck $dX_t = -\theta X_t\,dt + \sigma\,dB_t$ con $\theta = 1/60\text{ s}^{-1}$, $\sigma = 0.04\text{ s}^{-1/2}$ y $X_0 \sim \mathcal{N}(0, \sigma^2/(2\theta))$.
2. **Discretización de Euler–Maruyama**: se implementó el esquema discreto con paso $\Delta t = 0.1\text{ s}$ ($6000$ pasos):
   $$X_{k+1} = (1 - \theta\Delta t)X_k + \sigma\sqrt{\Delta t}\,Z_k, \qquad Z_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,1).$$
3. **Verificación de varianza estacionaria ($N = 1000$ trayectorias)**: se contrastó la varianza muestral contra el valor teórico $\sigma^2/(2\theta) = 0.048000$ y el error relativo esperado $\sqrt{2/N} \approx 4.47\,\%$:
   - En $t = 300\text{ s}$: $s^2 = 0.051048$ (error relativo $6.35\,\%$).
   - En $t = 600\text{ s}$: $s^2 = 0.045918$ (error relativo $4.34\,\%$).
4. **Visualización (Figura 1)**: se graficaron $5$ trayectorias de $\lambda(t)$ sobre $m(t)$ en `figures/fig1_trayectorias_trafico.pdf`.
5. **Interpretación física de $\theta$ y $\sigma$**: se analizó la tasa de reversión (persistencia $\tau = 1/\theta$) y la volatilidad ($\sigma$), así como el efecto de duplicar cada parámetro sobre las ráfagas de tráfico.

### Parte 2 — Validación de Monte Carlo y saturación del servidor — ✅ Completada
1. **Validación en caso conocido**: se estimó $P(X(600) > 0.2)$ con $10^5$ simulaciones de Euler–Maruyama en memoria $O(N)$ y subconjuntos anidados $N = 10, 10^2, 10^3, 10^4, 10^5$, comparando frente al valor exacto estacionario $p = 0.180655$.
2. **Convergencia y cobertura (Figura 2)**: se calcularon el error absoluto $|\hat{p}_N - p|$ y el intervalo de confianza de Wilson del $95\,\%$ ($z = 1.96$). En `figures/fig2_validacion_montecarlo.pdf` se verificó que la semiamplitud decae con pendiente log-log $-0.4979 \approx -1/2$ (proporcional a $1/\sqrt{N}$) y que $p$ queda contenido en el intervalo para todo $N$.
3. **Saturación del servidor ($c = 2, \dots, 7$, $N = 1000$)**: usando números aleatorios comunes y umbral $8c\text{ peticiones/s}$ ($80\,\%$ de $10\text{ pet/s}$ por réplica), se estimaron con IC del $95\,\%$:
   - Probabilidad de saturación (IC de Wilson).
   - Tiempo total en saturación en segundos (IC normal).
   - Peticiones por encima del umbral $\int_0^{600} (\lambda(t) - 8c)^+\,dt$ (IC normal).
4. **Decisión y comparación determinista**:
   - **Criterio estocástico (extremo superior de Wilson $< 5\,\%$)**: **$c = 6$ réplicas** ($\hat{p} = 1.20\,\%$, IC $95\,\%$: $[0.69\,\%,\, 2.09\,\%]$).
   - **Criterio determinista** (solo pico $m(180) = 25\text{ pet/s}$): $c_{\text{det}} = 4$ réplicas, con el cual el sistema en realidad se satura el $50.40\,\%$ de las veces (IC $[47.31\,\%,\, 53.49\,\%]$).

### Parte 3 — Reporte formal en LaTeX (máximo 2 páginas) — ⏳ Pendiente
1. Redactar el documento formal en párrafos con ecuaciones en LaTeX y exactamente las 4 secciones exigidas: *Título* (con autores, enlace a YouTube y repositorio), *Modelo*, *Resultados* (Cuadro 1 y máximo 2 figuras citadas sin duplicación) y *Conclusiones*.
2. Verificar el cumplimiento estricto del límite de **dos páginas** incluidas figuras y tablas.

### Parte 4 — Notebook complementario y guía para el video — ⏳ Pendiente
1. Crear `demo_video.ipynb` importando los módulos de `src/` para mostrar la ejecución en pantalla de forma clara y reproducible.
2. Preparar una pauta cronometrada ($\le 10$ minutos) dividida entre los 2 integrantes, enfocada en las decisiones de implementación sin leer un guion.
