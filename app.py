# -*- coding: utf-8 -*-
"""
Aplicación Streamlit — Proyecto Final IA II (ISWZ3402)
Análisis Espaciotemporal y Pronóstico de Accidentes de Tránsito en Ecuador
(DBSCAN + Ensamble SARIMA/Prophet/LSTM — reproducción Urban Sci. 2026, 10, 280)

Ejecución:  streamlit run app.py
Requiere la carpeta `results/` generada por el notebook Final_Project_AI.ipynb.
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Siniestros de Tránsito Ecuador — IA II",
                   page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
        }
        h1 {
            margin-bottom: 0.15rem;
        }
        .app-note {
            color: var(--st-text-color);
            opacity: 0.8;
            font-size: 0.95rem;
            line-height: 1.5;
        }
        .app-card {
            border: 1px solid var(--st-border-color);
            border-radius: 0.9rem;
            padding: 1rem 1.1rem;
            background: var(--st-background-color);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# ---------------------------------------------------------------- utilidades
@st.cache_data
def cargar_csv(nombre, **kw):
    ruta = os.path.join(RESULTS, nombre)
    if not os.path.exists(ruta):
        return None
    return pd.read_csv(ruta, **kw)

def falta(nombre):
    st.warning(f"No se encontró `results/{nombre}`. Ejecuta primero el notebook "
               "`Final_Project_AI.ipynb` para generar los artefactos.")

def imagen(nombre, caption=None):
    ruta = os.path.join(RESULTS, nombre)
    if os.path.exists(ruta):
        st.image(ruta, caption=caption, width="stretch")
    else:
        falta(nombre)

# ---------------------------------------------------------------- encabezado
st.title("🚦 Análisis Espaciotemporal de Siniestros de Tránsito en Ecuador")
st.markdown(
    "**Proyecto Final — Inteligencia Artificial II (ISWZ3402)** · Reproducción del paper "
    "*Spatiotemporal Analysis and Forecasting of Traffic Accidents in Ecuador Using DBSCAN "
    "and Ensemble Time Series Modeling* (Urban Sci. 2026, 10, 280) · "
    "Dataset: 166,685 siniestros, ene-2017 → abr-2024."
)

c1, c2, c3 = st.columns(3)
c1.markdown("<div class='app-card'><strong>Explora</strong><div class='app-note'>Resumen, espacial, temporal y pronóstico en un flujo claro.</div></div>", unsafe_allow_html=True)
c2.markdown("<div class='app-card'><strong>Compara</strong><div class='app-note'>Tablas y figuras alineadas para lectura rápida.</div></div>", unsafe_allow_html=True)
c3.markdown("<div class='app-card'><strong>Tema</strong><div class='app-note'>Light/dark desde Settings de Streamlit.</div></div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Panel de navegación")
    st.caption("Usa las pestañas principales para explorar el análisis.")
    st.info("Tema: Streamlit permite alternar light/dark desde **Settings** o según el sistema del usuario.")
    st.markdown(
        """
        <div class="app-card">
        <div><strong>Recomendación UX</strong></div>
        <div class="app-note">Abre primero <em>Resumen</em> para entender la historia, luego <em>Espacial</em>,
        <em>Temporal</em> y finalmente <em>Pronóstico</em>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

tab_res, tab_esp, tab_tmp, tab_fc, tab_conc = st.tabs(
    ["📌 Resumen", "🗺️ Análisis espacial (DBSCAN)", "📈 Análisis temporal",
     "🔮 Pronóstico (Ensamble)", "✅ Conclusiones"])

# ================================================================ RESUMEN
with tab_res:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Siniestros analizados", "166,685")
    c2.metric("Clusters nacionales (DBSCAN)", "153", help="ε=1.0 km, minPts=45 — coincide con el paper")
    c3.metric("Ruido nacional", "19.34 %")
    c4.metric("Outliers temporales (|Z|>2)", "6", help="dic-2017 y mar–jul 2020 (COVID)")

    st.markdown("""
### ¿Qué hace este proyecto?
1. **Parte espacial (50%)** — detecta *hotspots* de siniestralidad con **DBSCAN**
   (métrica Haversine) a escala nacional y metropolitana (Quito, Guayaquil), evaluados con
   *Silhouette* y *Davies-Bouldin*, y rankeados por **densidad de víctimas por km²**.
2. **Parte temporal (50%)** — modela la serie mensual de siniestros con tratamiento de
   outliers (Z-score ±2σ) y pronostica con un **ensamble ponderado por el inverso del RMSE**
   que combina **SARIMA, Prophet y dos LSTM** (directa a 12 meses y recursiva h=3).

### Resultados de replicación destacados
| Resultado | Paper | Este proyecto |
|---|---|---|
| Clusters nacionales / ruido | 153 / 19.34% | **153 / 19.34%** ✅ |
| Tabla 2 (víctimas, muertes, tasas top-10) | — | **idéntica a la unidad** ✅ |
| Outliers y Z-scores (Tabla 5) | 6 outliers | **idénticos** ✅ |
| SARIMA Ecuador | (1,1,2)(1,0,2)₁₂ | **mismo orden vía auto_arima** ✅ |
| SARIMA Quito | (0,1,1)(0,0,1)₁₂ | **mismo orden vía auto_arima** ✅ |
""")
    tabla8 = cargar_csv("tabla8_metricas.csv")
    if tabla8 is not None:
        mejores = tabla8.loc[tabla8.groupby("Region")["RMSE"].idxmin()]
        st.markdown("**Mejor modelo por región (RMSE en los 12 meses de prueba):**")
        st.dataframe(mejores[["Region", "Modelo", "RMSE", "MAE"]].set_index("Region"),
                     width="stretch")

# ================================================================ ESPACIAL
with tab_esp:
    st.subheader("Hotspots nacionales — DBSCAN (ε=1.0 km, minPts=45)")
    col1, col2 = st.columns([1.15, 1])
    with col1:
        imagen("fig6_mapa_nacional.png", "Clusters nacionales; Quito y Guayaquil resaltados")
    with col2:
        top_nac = cargar_csv("tabla2_top_nacional.csv", index_col=0)
        if top_nac is not None:
            st.markdown("**Top-10 clusters nacionales (réplica Tabla 2 del paper)** — "
                        "*Total = víctimas (fallecidos + lesionados)*")
            st.dataframe(top_nac, width="stretch", height=390)
        else:
            falta("tabla2_top_nacional.csv")

    st.markdown("---")
    st.subheader("Mapa interactivo de puntos por cluster")
    puntos = cargar_csv("puntos_nacional.csv")
    ciudad = st.radio("Ámbito", ["Nacional (muestra 40k)", "Quito", "Guayaquil"], horizontal=True)
    if ciudad == "Quito":
        puntos = cargar_csv("puntos_quito.csv"); col_cl = "CLUSTER_METRO"
    elif ciudad == "Guayaquil":
        puntos = cargar_csv("puntos_guayaquil.csv"); col_cl = "CLUSTER_METRO"
    else:
        col_cl = "CLUSTER_NAC"
    if puntos is not None:
        solo_clusters = st.checkbox("Mostrar solo puntos clusterizados (ocultar ruido)", value=True)
        p = puntos if not solo_clusters else puntos[puntos[col_cl] >= 0]
        p = p.rename(columns={"LATITUD_Y": "lat", "LONGITUD_X": "lon"})
        max_pts = st.slider("Máx. puntos a dibujar", 2000, 40000, 15000, step=1000)
        if len(p) > max_pts:
            p = p.sample(max_pts, random_state=42)
        st.map(p[["lat", "lon"]], size=8)
        st.caption(f"{len(p):,} puntos mostrados — {ciudad}")
    else:
        falta("puntos_nacional.csv")

    st.markdown("---")
    st.subheader("Hotspots metropolitanos (ε=0.2 km, minPts=60)")
    cq, cg = st.columns(2)
    with cq:
        imagen("fig8_quito.png", "Quito — top 10 por densidad de víctimas")
        t3 = cargar_csv("tabla3_top_quito.csv", index_col=0)
        if t3 is not None:
            st.dataframe(t3, width="stretch", height=280)
    with cg:
        imagen("fig9_guayaquil.png", "Guayaquil — top 10 por densidad de víctimas")
        t4 = cargar_csv("tabla4_top_guayaquil.csv", index_col=0)
        if t4 is not None:
            st.dataframe(t4, width="stretch", height=280)

    with st.expander("🔬 Sensibilidad de parámetros (grid search, réplica Fig. 5)"):
        g1, g2 = st.columns(2)
        with g1: imagen("fig5_grid_nacional.png", "Grid nacional")
        with g2: imagen("fig5_grid_metro.png", "Grid metropolitano")
        grid = cargar_csv("grid_nacional.csv")
        if grid is not None:
            st.dataframe(grid, width="stretch", height=240)

# ================================================================ TEMPORAL
with tab_tmp:
    st.subheader("Serie mensual y outliers (Z-score ±2σ)")
    imagen("fig10_outliers.png", "Outliers detectados y ajustados a la media mensual calendario")
    st.info("Sugerencia UX: selecciona pocas regiones para comparar mejor la forma de las series.")
    c1, c2 = st.columns(2)
    with c1:
        t5 = cargar_csv("tabla5_outliers.csv", index_col=0)
        if t5 is not None:
            st.markdown("**Outliers detectados (réplica Tabla 5)** — idénticos al paper")
            st.dataframe(t5, width="stretch")
    with c2:
        t6 = cargar_csv("tabla6_sensibilidad.csv")
        if t6 is not None:
            st.markdown("**Sensibilidad del umbral (réplica Tabla 6)** — ±2σ es el óptimo")
            st.dataframe(t6, width="stretch")
    imagen("fig11_sensibilidad.png")

    st.markdown("---")
    st.subheader("Series mensuales por región")
    series = cargar_csv("series_mensuales.csv", index_col=0, parse_dates=True)
    if series is not None:
        sel = st.multiselect("Regiones", list(series.columns), default=list(series.columns))
        if sel:
            st.line_chart(series[sel])
    else:
        falta("series_mensuales.csv")

    st.markdown("---")
    st.subheader("EDA temporal — patrones estructurales y extras")
    imagen("fig2_horaria.png", "Distribución horaria por año (picos 07–09h y 18–20h)")
    imagen("fig3_tendencias.png", "Tendencias con changepoints (PELT)")
    imagen("fig4_severidad.png", "Divergencia frecuencia vs severidad: los fallecidos crecen")
    imagen("eda_extras.png", "Extras: heatmap día×hora, estacionalidad mensual, día de semana, tipos")

# ================================================================ FORECAST
with tab_fc:
    st.subheader("Comparación de modelos en el período de prueba (may-2023 → abr-2024)")
    tabla8 = cargar_csv("tabla8_metricas.csv")
    if tabla8 is not None:
        reg = st.selectbox("Región", ["ECUADOR", "QUITO", "GUAYAQUIL"])
        t = tabla8[tabla8.Region == reg].sort_values("RMSE").reset_index(drop=True)
        st.dataframe(t, width="stretch")

        pt = cargar_csv(f"pred_test_{reg}.csv", index_col=0, parse_dates=True)
        series = cargar_csv("series_mensuales.csv", index_col=0, parse_dates=True)
        if pt is not None and series is not None:
            real = series[reg].reindex(pt.index)
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(real.index, real.values, "k-o", lw=2, ms=4, label="Real")
            for colm in pt.columns:
                ax.plot(pt.index, pt[colm], lw=1.4 if "Ensemble_W" in colm else 0.9,
                        alpha=1.0 if "Ensemble_W" in colm else 0.75, label=colm)
            ax.legend(fontsize=7, ncol=3); ax.set_ylabel("Siniestros/mes")
            ax.set_title(f"{reg}: real vs. predicciones en test")
            st.pyplot(fig)

        pesos = cargar_csv("tabla7_pesos.csv", index_col=0)
        if pesos is not None:
            st.markdown("**Pesos del ensamble (inverso del RMSE, réplica Tabla 7):**")
            st.dataframe(pesos, width="stretch")
    else:
        falta("tabla8_metricas.csv")

    st.markdown("---")
    st.subheader("Pronóstico fuera de muestra (may-2024 → abr-2026)")
    imagen("fig13_forecast.png")
    reg2 = st.selectbox("Ver tabla de pronóstico para", ["ECUADOR", "QUITO", "GUAYAQUIL"], key="fut")
    fut = cargar_csv(f"pred_futuro_{reg2}.csv", index_col=0, parse_dates=True)
    if fut is not None:
        st.line_chart(fut)
        with st.expander("Ver valores pronosticados"):
            st.dataframe(fut.round(1), width="stretch")

# ================================================================ CONCLUSIONES
with tab_conc:
    st.markdown("""
### Conclusiones principales

1. **Replicación verificada del paper** con el mismo dataset: 153 clusters nacionales con
   19.34% de ruido (idéntico), Tabla 2 de hotspots reproducida **a la unidad**, los 6 outliers
   temporales con Z-scores idénticos y los órdenes SARIMA de Ecuador y Quito seleccionados
   automáticamente por `auto_arima`.
2. **El riesgo vial no es aleatorio en el espacio**: dos macro-hotspots (Guayaquil y Quito)
   concentran la mayor parte de las víctimas, con perfiles opuestos — GYE: máxima densidad con
   fatalidad moderada (0.044); UIO: menor volumen pero **tasa de fatalidad 70% mayor** (0.075).
3. **Ni en el tiempo**: doble pico diario (07–09h, 18–20h), máximo en viernes/sábado noche,
   diciembre como mes crítico, y quiebre estructural COVID-2020 con recuperación a un baseline
   inferior… pero con **fallecidos en aumento** → se requieren políticas *severity-aware*.
4. **No hay modelo universalmente superior**: en el paper gana el **ensamble ponderado** a escala
   nacional, **Prophet** en Quito y **SARIMA** en Guayaquil; en nuestra ejecución los ganadores por
   región se intercambian marginalmente entre modelos de desempeño casi idéntico (ver pestaña
   Pronóstico) — la conclusión estructural es la misma: la selección debe ser empírica y por serie.
5. **Uso institucional**: priorización de inversión por densidad de víctimas por km², operativos
   en ventanas horarias críticas dentro de los polígonos top-10, y presupuesto anual informado
   por el pronóstico a 12–24 meses.

### Limitaciones
- DBSCAN ignora la topología de la red vial; el convex hull sobreestima áreas de corredores.
- Solo 88 observaciones mensuales (las LSTM operan bajo su régimen ideal de datos).
- Modelos univariados (sin clima, feriados móviles, parque automotor) y datos 2024 parciales.

---
*Autor: Martin Jimenez · UDLA · Inteligencia Artificial II · 2026*
""")
