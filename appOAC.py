"""
app.py — Oscilador Armónico Cuántico: Visualizador Interactivo
==============================================================
Unidades naturales: ℏ = m = ω = 1
  · Autovalores:    E_n = n + 1/2
  · Autofunciones:  ψ_n(x) = [2^n n! √π]^{-1/2} H_n(x) exp(-x²/2)

Módulos visuales:
  Tab 1 — Isosuperficies 3D del OAC tridimensional
  Tab 2 — Evolución temporal del estado coherente 2D (Lissajous cuántico)
  Tab 3 — Función de Wigner con zonas de cuasi-probabilidad negativa

Despliegue: Streamlit Community Cloud (repositorio público en GitHub)
Dependencias: ver requirements.txt al final del fichero
"""

# ═══════════════════════════════════════════════════════════════════════════
# 1.  IMPORTACIONES
# ═══════════════════════════════════════════════════════════════════════════

import time
import numpy as np
import streamlit as st
from scipy.special import eval_hermite, eval_laguerre
from math import factorial
import plotly.graph_objects as go

# ═══════════════════════════════════════════════════════════════════════════
# 2.  CONFIGURACIÓN DE PÁGINA  (debe ser la PRIMERA llamada a Streamlit)
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Oscilador Armónico Cuántico",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS mínimo para estética oscura coherente
st.markdown("""
<style>
/* Fondo del área principal ligeramente más oscuro */
.stApp { background-color: #0d1117; }
/* Quitar padding superior excesivo */
.block-container { padding-top: 1.2rem !important; }
/* Ocultar el footer de Streamlit */
footer { visibility: hidden; }
/* Tarjetas de métricas con borde sutil */
[data-testid="metric-container"] {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px 14px;
}
/* Separador horizontal más visible */
hr { border-color: #30363d !important; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# 3.  FUNCIONES FÍSICAS  (cacheadas para evitar recálculo entre re-ejecuciones)
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data
def psi_1d(x: np.ndarray, n: int) -> np.ndarray:
    """
    Función de onda normalizada del OAC 1D en unidades naturales (ℏ=m=ω=1).

    Fórmula:
        ψ_n(x) = N_n · H_n(x) · exp(−x²/2)
        N_n = [2^n · n! · √π]^{−1/2}

    H_n son los polinomios de Hermite del físico: H_n(x) = (-1)^n e^{x²} d^n/dx^n e^{-x²}
    Implementados en scipy.special.eval_hermite (valores exactos).

    Parámetros
    ----------
    x : np.ndarray  — coordenadas espaciales (array 1D)
    n : int         — número cuántico principal (n ≥ 0)

    Retorna
    -------
    np.ndarray con ψ_n evaluada en cada punto de x
    """
    # Factor de normalización exacto
    N_n = 1.0 / np.sqrt((2.0 ** n) * factorial(n) * np.sqrt(np.pi))
    # Polinomio de Hermite del físico en cada punto
    Hn = eval_hermite(n, x)
    # Función de onda completa: Hermite × gaussiana
    return N_n * Hn * np.exp(-0.5 * x * x)


@st.cache_data
def calcular_wigner(n: int,
                    x_arr: np.ndarray,
                    p_arr: np.ndarray) -> tuple:
    """
    Función de Wigner exacta para el autoestado |n⟩ del OAC 1D.

    Fórmula analítica (Groenewold 1946):
        W_n(x,p) = (−1)^n / π · exp(−(x²+p²)) · L_n(2(x²+p²))

    donde L_n(u) es el polinomio de Laguerre estándar de grado n
    [scipy.special.eval_laguerre].

    Propiedades fundamentales:
      · ∫∫ W_n(x,p) dx dp = 1     [normalización]
      · W_n puede ser negativo     [sin analogía clásica posible]
      · Solo W_0 es positiva definida (gaussiana = estado coherente α=0)
      · El estado n tiene exactamente n anillos con W < 0

    Parámetros
    ----------
    n     : número cuántico
    x_arr : array 1D de posiciones
    p_arr : array 1D de momentos

    Retorna
    -------
    X, P : meshgrid (indexing='xy'), shape (N_p, N_x)
    W    : array 2D con W_n(x,p)
    """
    # Malla 2D del espacio de fase (x,p)
    X, P = np.meshgrid(x_arr, p_arr, indexing='xy')
    r2 = X * X + P * P                                    # r² = x² + p²
    W = ((-1.0) ** n / np.pi) * np.exp(-r2) * eval_laguerre(n, 2.0 * r2)
    return X, P, W


def densidad_coherente_2d(alpha: float,
                           omega_x: float,
                           omega_y: float,
                           t: float,
                           x_arr: np.ndarray,
                           y_arr: np.ndarray) -> tuple:
    """
    Densidad de probabilidad |Ψ(x,y,t)|² del estado coherente 2D separable.

    Un estado coherente |α⟩ evoluciona sin dispersión (principio de Ehrenfest
    exacto para el OAC):
        |ψ_{α(t)}(x)|² = (1/√π) · exp(−(x − x₀(t))²)
        x₀(t) = √2 · |α| · cos(ω t)    [centro del paquete]

    En 2D con frecuencias distintas, el estado es un producto tensorial:
        |Ψ(x,y,t)|² = |ψ_{αx(t)}(x)|² · |ψ_{αy(t)}(y)|²

    Con ωy/ωx irracional la trayectoria clásica es una curva de Lissajous abierta.

    Parámetros
    ----------
    alpha              : |α|, módulo del parámetro coherente (real, igual en x e y)
    omega_x, omega_y   : frecuencias angulares en x e y
    t                  : instante temporal
    x_arr, y_arr       : arrays 1D de coordenadas

    Retorna
    -------
    rho2d  : densidad 2D, shape (Ny, Nx) — convención heatmap (fila=y, col=x)
    x0, y0 : posición instantánea del centro del paquete
    """
    # Centro clásico del paquete de onda (⟨x⟩(t) y ⟨y⟩(t))
    x0 = np.sqrt(2.0) * alpha * np.cos(omega_x * t)
    y0 = np.sqrt(2.0) * alpha * np.cos(omega_y * t)

    # Gaussianas 1D exactas (anchura = 1 en unidades naturales)
    rho_x = np.exp(-(x_arr - x0) ** 2) / np.sqrt(np.pi)   # shape (Nx,)
    rho_y = np.exp(-(y_arr - y0) ** 2) / np.sqrt(np.pi)   # shape (Ny,)

    # Producto exterior: rho[j,i] = rho_y[j] · rho_x[i]
    rho2d = np.outer(rho_y, rho_x)

    return rho2d, x0, y0


# ═══════════════════════════════════════════════════════════════════════════
# 4.  BARRA LATERAL — TODOS LOS CONTROLES
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("⚙️ Controles")
    st.markdown("**Unidades naturales:** ℏ = m = ω = 1  |  $E_n = n + \\frac{1}{2}$")

    # ── Tab 1: Isosuperficies 3D ──────────────────────────────────────────
    st.markdown("---")
    st.subheader("📦 Isosuperficies 3D")

    nx_v = st.slider("Número cuántico $n_x$", 0, 4, 1, key="nx")
    ny_v = st.slider("Número cuántico $n_y$", 0, 4, 0, key="ny")
    nz_v = st.slider("Número cuántico $n_z$", 0, 4, 0, key="nz")

    # Energía del estado 3D en unidades naturales
    E_3d = (nx_v + 0.5) + (ny_v + 0.5) + (nz_v + 0.5)
    st.info(f"**E** ({nx_v},{ny_v},{nz_v}) = **{E_3d:.1f}** ℏω")

    iso_frac = st.slider(
        "Umbral exterior (fracción del máximo)",
        min_value=0.01, max_value=0.50,
        value=0.08, step=0.01,
        help="Fracción de |Ψ|²_máx que define la isosuperficie exterior. "
             "Valores pequeños → superficie más grande."
    )

    # ── Tab 2: Estado coherente 2D ────────────────────────────────────────
    st.markdown("---")
    st.subheader("🌊 Estado coherente 2D")

    alpha_v = st.slider(
        "|α| — amplitud coherente",
        1.0, 4.0, 2.0, 0.1,
        help="Módulo del parámetro coherente. El número medio de cuantos es ⟨n⟩ = |α|²."
    )
    st.caption(f"⟨n⟩ = |α|² = {alpha_v ** 2:.1f}  |  ⟨E⟩ = {alpha_v**2 + 0.5:.1f} ℏω")

    t_slider = st.slider(
        "Tiempo t",
        0.0, float(4 * np.pi),
        value=0.0, step=0.05, format="%.2f"
    )
    play_btn = st.button("▶ Animar (Play)", use_container_width=True)

    # ── Tab 3: Función de Wigner ──────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔮 Función de Wigner")

    n_wig = st.slider("Nivel cuántico $n$", 0, 8, 3, key="nw")
    E_wig = n_wig + 0.5
    r_clasico = np.sqrt(2.0 * E_wig)          # radio de la trayectoria clásica
    st.caption(
        f"E_{n_wig} = {E_wig:.1f} ℏω  |  radio clásico √(2E) = {r_clasico:.3f}"
    )

# ═══════════════════════════════════════════════════════════════════════════
# 5.  CABECERA PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

st.title("⚛️ Oscilador Armónico Cuántico — Visualizador Interactivo")

st.markdown(r"""
$$
\hat{H} = \frac{\hat{p}^2}{2m} + \frac{m\omega^2\hat{x}^2}{2}
\;\xrightarrow{\;\hbar = m = \omega = 1\;}\;
\hat{H} = \frac{\hat{p}^2}{2} + \frac{\hat{x}^2}{2},
\qquad E_n = n + \frac{1}{2},
\qquad \psi_n(x) = \frac{H_n(x)\,e^{-x^2/2}}{\sqrt{2^n\,n!\,\sqrt{\pi}}}
$$
""")
st.markdown(
    "Mueve los **sliders de la barra lateral** para explorar cada módulo de forma interactiva."
)

# ═══════════════════════════════════════════════════════════════════════════
# 6.  TABS PRINCIPALES
# ═══════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3 = st.tabs([
    "📦  Isosuperficies 3D",
    "🌊  Estado Coherente 2D",
    "🔮  Función de Wigner",
])

# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — ISOSUPERFICIES 3D DEL OAC TRIDIMENSIONAL
# ───────────────────────────────────────────────────────────────────────────
with tab1:

    # Información del estado en métricas
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Estado (nx, ny, nz)", f"({nx_v}, {ny_v}, {nz_v})")
    mc2.metric("Energía E", f"{E_3d:.1f} ℏω")
    mc3.metric("Número cuántico total N", str(nx_v + ny_v + nz_v))

    st.latex(
        r"\Psi_{n_x n_y n_z}(x,y,z) = \psi_{n_x}(x)\,\psi_{n_y}(y)\,\psi_{n_z}(z)"
        r"\qquad |\Psi|^2 \text{ renderizado como isosuperficies con Plotly}"
    )

    # ── Construcción de la malla 3D ──────────────────────────────────────
    # El autoestado ψ_n decae fuera de |x| ≈ √(2n+1) (radio clásico).
    # El dominio se adapta automáticamente al nivel cuántico más alto.
    n_max_3d = max(nx_v, ny_v, nz_v)
    L3 = max(4.5, np.sqrt(2.0 * (n_max_3d + 1)) + 3.0)   # radio clásico + margen
    N3 = 45   # puntos por eje (45³ = 91 125 puntos; equilibrio calidad/velocidad)

    x3 = np.linspace(-L3, L3, N3)
    y3 = np.linspace(-L3, L3, N3)
    z3 = np.linspace(-L3, L3, N3)

    # Densidades 1D al cuadrado en cada eje
    rho_x1d = psi_1d(x3, nx_v) ** 2   # |ψ_{nx}(x)|²,  shape (N3,)
    rho_y1d = psi_1d(y3, ny_v) ** 2   # |ψ_{ny}(y)|²,  shape (N3,)
    rho_z1d = psi_1d(z3, nz_v) ** 2   # |ψ_{nz}(z)|²,  shape (N3,)

    # Densidad 3D por producto tensorial con broadcasting de NumPy.
    # rho3d[i,j,k] = |ψ_x(x_i)|² · |ψ_y(y_j)|² · |ψ_z(z_k)|²
    rho3d = (rho_x1d[:, None, None] *
             rho_y1d[None, :, None] *
             rho_z1d[None, None, :])     # shape (N3, N3, N3), indexing ij

    # Meshgrid consistente con indexing='ij' para Plotly (necesita arrays 1D)
    Xg, Yg, Zg = np.meshgrid(x3, y3, z3, indexing='ij')

    # Aplanar a arrays 1D (float32 → menor memoria y transferencia al navegador)
    X_f = Xg.ravel().astype(np.float32)
    Y_f = Yg.ravel().astype(np.float32)
    Z_f = Zg.ravel().astype(np.float32)
    rho_f = rho3d.ravel().astype(np.float32)

    rho_max = float(rho_f.max())

    # ── Definición de los dos niveles de isosuperficie ───────────────────
    # Exterior: controlada por el slider (región de baja densidad, grande)
    val_out = iso_frac * rho_max

    # Interior: región de alta densidad (más opaca, más pequeña)
    val_in = 0.45 * rho_max

    # Si la exterior se acerca o supera a la interior, elevar la interior
    if val_in <= val_out * 1.25:
        val_in = min(val_out * 5.0, 0.82 * rho_max)

    # Tolerancia ±eps alrededor de cada valor (necesaria para go.Isosurface)
    eps = 0.012 * rho_max

    fig1 = go.Figure()

    # ── Isosuperficie EXTERIOR: opacidad baja (nube exterior semitransparente)
    fig1.add_trace(go.Isosurface(
        x=X_f, y=Y_f, z=Z_f, value=rho_f,
        isomin=val_out - eps,
        isomax=val_out + eps,
        surface_count=1,
        colorscale="Plasma",
        cmin=0.0, cmax=rho_max,
        opacity=0.17,                           # muy transparente: se ve el interior
        showscale=False,
        caps=dict(x_show=False, y_show=False, z_show=False),
        name=f"|Ψ|² ≈ {val_out:.2e} (exterior)",
        showlegend=True,
    ))

    # ── Isosuperficie INTERIOR: opaca (núcleos de alta probabilidad)
    fig1.add_trace(go.Isosurface(
        x=X_f, y=Y_f, z=Z_f, value=rho_f,
        isomin=val_in - eps,
        isomax=val_in + eps,
        surface_count=1,
        colorscale="Plasma",
        cmin=0.0, cmax=rho_max,
        opacity=0.72,                           # opaca: resalta los máximos
        caps=dict(x_show=False, y_show=False, z_show=False),
        name=f"|Ψ|² ≈ {val_in:.2e} (interior)",
        showlegend=True,
        colorbar=dict(                          # barra de color solo en la traza interna
            title="|Ψ|²",
            titlefont=dict(color="white"),
            tickfont=dict(color="white"),
            x=1.02,
        ),
    ))

    fig1.update_layout(
        template="plotly_dark",
        height=640,
        paper_bgcolor="black",
        margin=dict(l=0, r=0, t=55, b=0),
        title=dict(
            text=(f"Ψ<sub>{nx_v},{ny_v},{nz_v}</sub>(x,y,z)  —  "
                  f"E = {E_3d:.1f} ℏω  |  N = n_x+n_y+n_z = {nx_v+ny_v+nz_v}  |  "
                  f"Giro libre con el ratón"),
            font=dict(size=13, color="white"),
        ),
        scene=dict(
            bgcolor="black",
            xaxis=dict(title="x", gridcolor="#1a1a2e",
                       backgroundcolor="black", showbackground=True),
            yaxis=dict(title="y", gridcolor="#1a1a2e",
                       backgroundcolor="black", showbackground=True),
            zaxis=dict(title="z", gridcolor="#1a1a2e",
                       backgroundcolor="black", showbackground=True),
            camera=dict(eye=dict(x=1.6, y=1.4, z=1.0)),    # ángulo inicial
            aspectmode="cube",                                # escala igual en los 3 ejes
        ),
        legend=dict(
            x=0.01, y=0.98,
            bgcolor="rgba(0,0,0,0.55)",
            font=dict(color="white", size=11),
            bordercolor="#30363d",
            borderwidth=1,
        ),
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.caption(
        "🖱️ Arrastra para rotar · Rueda del ratón para zoom · "
        "Doble clic en la escena para resetear · "
        "Clic en la leyenda para mostrar/ocultar cada capa"
    )

# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — EVOLUCIÓN TEMPORAL DEL ESTADO COHERENTE 2D
# ───────────────────────────────────────────────────────────────────────────
with tab2:

    with st.expander("📖 Fundamento teórico", expanded=False):
        st.markdown(r"""
        Un **estado coherente** $|\alpha\rangle$ es autoestado del operador de aniquilación
        $\hat{a}|\alpha\rangle = \alpha|\alpha\rangle$.

        **Evolución exacta:** $|\alpha(t)\rangle = |\alpha e^{-i\omega t}\rangle$
        — el paquete oscila sin dispersión (principio de Ehrenfest exacto para el OAC).

        **Densidad de probabilidad 1D exacta:**
        $$|\psi_\alpha(x,t)|^2 = \frac{1}{\sqrt{\pi}}\exp\!\Big[-(x - \sqrt{2}\,|\alpha|\cos\omega t)^2\Big]$$

        **En 2D con $\omega_x = 1$, $\omega_y = \sqrt{2}$ (inconmensurables):**
        $$|\Psi(x,y,t)|^2 = |\psi_{\alpha_x(t)}(x)|^2 \cdot |\psi_{\alpha_y(t)}(y)|^2$$
        $$\langle x\rangle(t) = \sqrt{2}|\alpha|\cos(t), \qquad
          \langle y\rangle(t) = \sqrt{2}|\alpha|\cos(\sqrt{2}\,t)$$

        Como $\omega_y/\omega_x = \sqrt{2}$ es irracional, la trayectoria es
        **cuasi-periódica** y llena densamente la región accesible.
        """)

    # Frecuencias inconmensurables para la curva de Lissajous cuántica
    OMEGA_X = 1.0            # frecuencia en x (unidades naturales)
    OMEGA_Y = np.sqrt(2.0)   # frecuencia en y (irracional → trayectoria abierta)

    def render_coherente(t_curr: float) -> go.Figure:
        """
        Construye el heatmap de |Ψ(x,y,t)|² con la trayectoria clásica superpuesta.

        Parámetros
        ----------
        t_curr : instante de tiempo actual

        Retorna
        -------
        go.Figure lista para renderizar
        """
        # Dominio espacial adaptado a la amplitud del estado coherente
        L2 = alpha_v * np.sqrt(2.0) + 3.5
        N2 = 220   # puntos por eje (220² = 48 400 puntos)

        x2 = np.linspace(-L2, L2, N2)
        y2 = np.linspace(-L2, L2, N2)

        # Densidad 2D y posición del centro en el instante t_curr
        rho2d, x0, y0 = densidad_coherente_2d(
            alpha_v, OMEGA_X, OMEGA_Y, t_curr, x2, y2
        )

        # Trayectoria clásica de Lissajous completa (curva en el plano xy)
        t_traj = np.linspace(0.0, 4.0 * np.pi, 1200)
        x_traj = np.sqrt(2.0) * alpha_v * np.cos(OMEGA_X * t_traj)
        y_traj = np.sqrt(2.0) * alpha_v * np.cos(OMEGA_Y * t_traj)

        fig2 = go.Figure()

        # ── Heatmap de densidad de probabilidad (colormap Inferno) ──
        fig2.add_trace(go.Heatmap(
            x=x2, y=y2, z=rho2d,
            colorscale="Inferno",
            zsmooth="best",
            showscale=True,
            colorbar=dict(
                title="|Ψ|²",
                titlefont=dict(color="white"),
                tickfont=dict(color="white"),
            ),
        ))

        # ── Trayectoria clásica de Lissajous (línea blanca semitransparente) ──
        fig2.add_trace(go.Scatter(
            x=x_traj, y=y_traj,
            mode="lines",
            line=dict(color="rgba(255,255,255,0.28)", width=1.5),
            name=f"Lissajous clásica (ωy = √2)",
        ))

        # ── Posición instantánea ⟨r⟩(t): punto blanco con halo cian ──
        fig2.add_trace(go.Scatter(
            x=[x0], y=[y0],
            mode="markers",
            marker=dict(
                color="white", size=13,
                line=dict(color="cyan", width=2.5),
            ),
            name=f"⟨r⟩ = ({x0:.2f}, {y0:.2f})",
        ))

        fig2.update_layout(
            template="plotly_dark",
            height=640,
            paper_bgcolor="black",
            plot_bgcolor="black",
            title=dict(
                text=(f"|Ψ(x,y,t)|²  —  |α| = {alpha_v:.1f},  "
                      f"t = {t_curr:.2f},  ωx = 1,  ωy = √2"),
                font=dict(size=14, color="white"),
            ),
            xaxis=dict(
                title="x",
                range=[-L2, L2],
                gridcolor="#0e0e1a",
                zerolinecolor="#333",
                constrain="domain",
            ),
            yaxis=dict(
                title="y",
                range=[-L2, L2],
                scaleanchor="x",   # misma escala en ambos ejes
                gridcolor="#0e0e1a",
                zerolinecolor="#333",
            ),
            legend=dict(
                x=0.01, y=0.99,
                bgcolor="rgba(0,0,0,0.55)",
                font=dict(color="white", size=11),
                bordercolor="#30363d",
                borderwidth=1,
            ),
            margin=dict(l=55, r=55, t=55, b=55),
        )
        return fig2

    # ── Contenedor vacío: se actualiza en el bucle de animación ──────────
    ph_t2 = st.empty()

    if play_btn:
        # MODO ANIMACIÓN: bucle con st.empty() que actualiza el placeholder
        t_curr = 0.0
        dt_anim = 0.10          # paso de tiempo por fotograma (≈ 25 FPS)
        t_fin = 4.0 * np.pi     # duración total de la animación

        while t_curr <= t_fin:
            ph_t2.plotly_chart(render_coherente(t_curr), use_container_width=True)
            time.sleep(0.04)    # pausa para limitar la tasa de actualización
            t_curr += dt_anim
    else:
        # MODO ESTÁTICO: instante controlado por el slider de tiempo
        ph_t2.plotly_chart(render_coherente(t_slider), use_container_width=True)

    st.markdown(
        r"**Curva de Lissajous cuántica:** con $\omega_y/\omega_x = \sqrt{2}$ irracional, "
        r"la trayectoria es cuasi-periódica y llena densamente el rectángulo "
        r"$[-\sqrt{2}|\alpha|,\,\sqrt{2}|\alpha|]^2$ cuando $t \to \infty$. "
        r"El estado coherente sigue la trayectoria clásica exactamente."
    )

# ───────────────────────────────────────────────────────────────────────────
# TAB 3 — FUNCIÓN DE WIGNER CON ZONAS DE PROBABILIDAD NEGATIVA
# ───────────────────────────────────────────────────────────────────────────
with tab3:

    # Fórmula de la función de Wigner del OAC
    st.latex(
        r"W_n(x,p) = \frac{(-1)^n}{\pi}\,e^{-(x^2+p^2)}"
        r"\,L_n\!\left(2(x^2+p^2)\right)"
    )

    # Explicación de la no-clasicidad
    st.info(
        "🔵 **Las zonas azules (W < 0) son la firma cuantitativa de no-clasicidad cuántica.** "
        "Ninguna distribución de probabilidad clásica puede tomar valores negativos: "
        "la positividad es un axioma de la probabilidad clásica. "
        "Las regiones $W < 0$ son una consecuencia directa del principio de "
        "incertidumbre de Heisenberg y no tienen ningún análogo en la mecánica clásica.",
        icon="⚛️",
    )

    # ── Cálculo de W_n(x,p) ──────────────────────────────────────────────
    # El radio de la trayectoria clásica con energía E_n es R = √(2E_n) = √(2n+1).
    # El dominio debe abarcar al menos esta región más un margen.
    L_wig = r_clasico + 2.5     # dominio ligeramente mayor que el radio clásico
    N_wig = 260                 # resolución del mapa (260² ≈ 67 600 puntos)

    x_w = np.linspace(-L_wig, L_wig, N_wig)
    p_w = np.linspace(-L_wig, L_wig, N_wig)

    # Calcular la función de Wigner (cacheada por Streamlit)
    _, _, W = calcular_wigner(n_wig, x_w, p_w)

    # Escala simétrica ±w_lim para que blanco = cero en el colormap divergente
    w_lim = float(np.abs(W).max())

    # ── Trayectoria clásica en el espacio de fase ─────────────────────────
    # p²/2 + x²/2 = E_n  →  x² + p² = 2E_n  (círculo de radio √(2E_n))
    theta_c = np.linspace(0.0, 2.0 * np.pi, 600)
    x_circ = r_clasico * np.cos(theta_c)
    p_circ = r_clasico * np.sin(theta_c)

    # ── Figura ────────────────────────────────────────────────────────────
    fig3 = go.Figure()

    # Heatmap con colormap divergente: rojo=W>0, blanco=W=0, azul=W<0
    fig3.add_trace(go.Heatmap(
        x=x_w, y=p_w, z=W,
        colorscale="RdBu_r",   # rojo positivo, azul negativo
        zmid=0.0,              # blanco centrado exactamente en W = 0
        zmin=-w_lim,
        zmax=w_lim,
        zsmooth="best",
        colorbar=dict(
            title="W(x,p)",
            titlefont=dict(color="white"),
            tickfont=dict(color="white"),
            tickformat=".3f",
        ),
    ))

    # Trayectoria clásica: curva de energía constante en el espacio de fase
    fig3.add_trace(go.Scatter(
        x=x_circ, y=p_circ,
        mode="lines",
        line=dict(color="white", width=2.2, dash="dash"),
        name=f"Trayectoria clásica  E = {E_wig:.1f} ℏω",
    ))

    fig3.update_layout(
        template="plotly_dark",
        height=640,
        paper_bgcolor="black",
        plot_bgcolor="black",
        title=dict(
            text=(f"Función de Wigner  W<sub>{n_wig}</sub>(x,p)  —  "
                  f"E<sub>{n_wig}</sub> = {E_wig:.1f} ℏω  |  "
                  f"radio clásico = {r_clasico:.3f}"),
            font=dict(size=14, color="white"),
        ),
        xaxis=dict(
            title="Posición  x",
            gridcolor="#1a1a2e",
            zerolinecolor="#444",
            scaleanchor="y",   # misma escala en x y p
        ),
        yaxis=dict(
            title="Momento  p",
            gridcolor="#1a1a2e",
            zerolinecolor="#444",
        ),
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(0,0,0,0.55)",
            font=dict(color="white", size=12),
            bordercolor="#30363d",
            borderwidth=1,
        ),
        margin=dict(l=65, r=65, t=65, b=65),
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ── Métricas cuantitativas ────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nivel n", str(n_wig))
    col2.metric("Energía E_n", f"{E_wig:.1f} ℏω")
    col3.metric("Radio clásico √(2E)", f"{r_clasico:.3f}")
    col4.metric("Mínimo de W  (no-clasicidad)", f"{float(W.min()):.4f}")

    # Descripción cualitativa dependiente del nivel cuántico
    if n_wig == 0:
        st.success(
            "✨ **Estado de vacío (n = 0):** la función de Wigner es una gaussiana "
            "positiva centrada en el origen del espacio de fase. "
            "Es el único autoestado del OAC con W ≥ 0 en toda la región de fase, "
            "y coincide con el estado coherente α = 0 (el estado cuántico más clásico posible)."
        )
    elif n_wig <= 2:
        st.warning(
            f"⚡ El autoestado |{n_wig}⟩ muestra **{n_wig} región(es) con W < 0** "
            f"en forma de anillo(s) concéntrico(s) que alternan signo. "
            f"La no-clasicidad es moderada pero ya viola la desigualdad de positividad clásica W ≥ 0."
        )
    else:
        st.markdown(
            f"El autoestado $|{n_wig}\\rangle$ presenta **{n_wig} anillo(s) con $W < 0$**, "
            f"dispuestos concéntricamente y alternando signo. "
            f"A medida que $n \\to \\infty$, la función de Wigner converge hacia "
            f"la distribución clásica uniforme sobre el círculo de energía $E_n$ "
            f"(principio de correspondencia de Bohr)."
        )

# ═══════════════════════════════════════════════════════════════════════════
# 7.  PIE DE PÁGINA
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "**OAC Cuántico** · Unidades naturales ℏ = m = ω = 1 · "
    "Construido con [Streamlit](https://streamlit.io) + "
    "[Plotly](https://plotly.com) + NumPy + SciPy"
)

# ═══════════════════════════════════════════════════════════════════════════
# requirements.txt — copia exacta del fichero a incluir en el repositorio
# ═══════════════════════════════════════════════════════════════════════════
#
# streamlit>=1.32.0
# numpy>=1.26.0
# scipy>=1.13.0
# plotly>=5.20.0
