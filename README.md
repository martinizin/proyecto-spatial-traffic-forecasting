# Análisis Espaciotemporal y Pronóstico de Accidentes de Tránsito en Ecuador

Proyecto final de Inteligencia Artificial II (ISWZ3402) que reproduce el estudio de *Urban Science 2026, 10, 280* usando DBSCAN para el análisis espacial y un ensamble SARIMA/Prophet/LSTM para el pronóstico temporal. La solución incluye un notebook ejecutado y una app en Streamlit para explorar resultados, mapas y pronósticos.

## Resumen

- **Objetivo**: analizar siniestros de tránsito en Ecuador desde una perspectiva espacial y temporal.
- **Tecnologías**: Python, Pandas, NumPy, Matplotlib, Streamlit, DBSCAN, SARIMA, Prophet y LSTM.
- **Entrega**: notebook, exportación HTML, aplicación web y artefactos generados en `results/`.

## Descripción

La aplicación explora siniestros de tránsito en Ecuador con dos enfoques complementarios:

- **Espacial**: detección de *hotspots* con DBSCAN a escala nacional y metropolitana.
- **Temporal**: análisis de series mensuales, detección de outliers y pronóstico mult modelo.

La interfaz principal está construida en **Streamlit** y muestra resúmenes, tablas, mapas, gráficos y conclusiones.

## Enfoque

- Reproducción de resultados del paper.
- Análisis geoespacial con métricas de densidad y clusters.
- Modelado temporal con tratamiento de outliers y comparación de modelos.
- Presentación visual pensada para exploración rápida y lectura académica.

## Resultados principales

| Resultado | Valor |
|---|---:|
| Siniestros analizados | 166,685 |
| Clusters nacionales (DBSCAN) | 153 |
| Ruido nacional | 19.34% |
| Outliers temporales | 6 |
| Réplica del paper | Tablas, figuras y pronósticos principales |

## Cómo ejecutar

### 1) Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2) Ejecutar la aplicación Streamlit

```bash
streamlit run app.py
```

> Nota: la app requiere la carpeta `results/` con los artefactos generados por el notebook `Final_Project_AI.ipynb`.

### 3) Ejecutar el notebook

```bash
jupyter notebook Final_Project_AI.ipynb
```

## Estructura principal

| Archivo / carpeta | Propósito |
|---|---|
| `app.py` | Aplicación Streamlit. |
| `Final_Project_AI.ipynb` | Notebook principal. |
| `results/` | Tablas, figuras y predicciones generadas. |
| `requirements.txt` | Dependencias del proyecto. |

## Checklist de entrega

- [ ] Notebook ejecutado.
- [ ] HTML exportado.
- [ ] App Streamlit verificada.
- [ ] `results/` presente con los artefactos.
