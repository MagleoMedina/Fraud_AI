# Fraud AI

Detección de fraude en transacciones bancarias con una red neuronal multicapa (MLP) implementada **desde cero en NumPy**. Incluye generación de datos sintéticos, entrenamiento, evaluación y gráficos de resultados.

## Funcionalidades

- Generación de un dataset sintético balanceado (`generador_dataset.py`).
- MLP con 6 entradas, dos capas ocultas (10 y 6 neuronas), activación ReLU y salida sigmoide.
- Entrenamiento con entropía cruzada durante 1500 épocas (`entrenar.py`).
- Evaluación con matriz de confusión, precisión, recall y F1 (`main.py`).
- Gráficos de curvas de aprendizaje y comparación de fraude real vs detectado.

## Stack

- Python 3.12+
- NumPy (red y álgebra)
- pandas
- scikit-learn (`StandardScaler`, métricas)
- Matplotlib
- joblib

## Estructura

```
generador_dataset.py   # crea dataset40.csv y dataset60.csv
entrenar.py            # entrena y guarda modelo + scaler + métricas
main.py                # evalúa el modelo y genera reportes
mlp.py                 # implementación de la MLP y serialización
dataset/               # datos generados (60% train, 40% test)
models/                # modelo_mlp.npz y scaler.pkl
metrics/               # historial de pérdida y exactitud
graphics/              # curvas, matriz de confusión, reporte, barras
```

## Instalación

```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

## Ejecución

```bash
# 1. generar datos
python generador_dataset.py

# 2. entrenar (guarda models/ y metrics/)
python entrenar.py

# 3. evaluar y graficar
python main.py
```

## Modelo

| Elemento | Valor |
| --- | --- |
| Entradas | 6 |
| Capas ocultas | 10 y 6 neuronas, ReLU |
| Salida | 1 neurona, sigmoide |
| Pérdida | cross-entropy |
| Épocas | 1500 |
| Normalización | `StandardScaler` |

## Notas

- El dataset es sintético: sirve para estudiar el algoritmo, no para evaluar un banco real.
- El sobremuestreo de fraudes se hace al generar el dataset, no durante el entrenamiento.
- Los artefactos (`models/`, `metrics/`, gráficos) se generan al ejecutar los scripts.
