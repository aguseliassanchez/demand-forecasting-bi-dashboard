# Modelo predictivo de unidades vendidas

Pipeline de forecasting mensual por producto y canal de venta, con foco en minimizar el error de predicción y en tomar cada decisión de diseño de forma trazable y defendible.

## 1. El problema

Predecir `unidades` vendidas por combinación **producto × canal de venta × mes**, sobre ~19 meses de historia, 2 canales (uno tipo retail partner/B2B, otro directo al consumidor) y un panel de productos desbalanceado (algunos con historia completa, otros recién lanzados).

## 2. Decisiones de diseño clave (y por qué)

| Decisión | Alternativas consideradas | Por qué se eligió esta |
|---|---|---|
| Usar la tabla de target provista tal cual, sin reconstruirla desde el detalle transaccional | Reconstruir el target agregando facturas línea por línea | La reconstrucción solo daba 36-57% de match exacto — indicaba lógica de negocio no expuesta en las columnas disponibles. Evita introducir errores propios de reconciliación. |
| Mantener valores negativos del target sin modificar | Tratarlos como error y llevarlos a 0 | Se verificó que, para el canal con dato de inventario, se cumple 100% la identidad contable `unidades = stock_final - stock_inicial + sell-through` — confirma que son devoluciones/ajustes reales. |
| Validación temporal *walk-forward* de 3 ventanas | Split aleatorio 80/20; rolling completo mes a mes | El split aleatorio es data leakage temporal (entrenaría con meses futuros para predecir meses pasados). El rolling completo fragmentaba demasiado una historia ya corta (19 meses). |
| Reportar RMSE, MAE y WMAPE en paralelo | Usar solo MAPE | MAPE se indefine/explota con valores cercanos a 0 o negativos, ambos presentes en los datos. |
| Dejar NaN nativo en features de productos nuevos (cold-start), sin excluirlos del training | Excluir esas filas hasta tener N meses de historia | Excluir un producto con muy poca historia equivale, en la práctica, a sacarlo casi por completo del entrenamiento — perjudica justo el caso que más se necesita predecir bien (productos nuevos). |
| 3 modelos en espectro de complejidad: Naive → Ridge → LightGBM | Solo Naive + LightGBM | Mostrar el espectro completo (sin aprendizaje → lineal simple → no lineal) permite defender la complejidad elegida con evidencia, no por default. |

## 3. Feature engineering (sin data leakage)

Regla general: ninguna columna del mismo mes que se predice puede usarse si no estaría disponible en el momento real de la predicción.

- Lags de 1, 2 y 3 meses del target, y media móvil de 3 meses (calculada con `shift(1)` antes del `rolling`, para no incluir el mes actual).
- Lags de las variables de inventario/sell-through (solo existen para el canal B2B).
- `cobertura_stock`: stock disponible / venta reciente promedio — agregada después de diagnosticar un caso donde el modelo fallaba al no anticipar una caída de reposición explicada por sobre-stock del cliente, no por falta de demanda (ver sección 5).
- Antigüedad del producto (meses desde su primera aparición) y estacionalidad (mes calendario).

## 4. Modelos comparados

| Modelo | RMSE | MAE | WMAPE |
|---|---|---|---|
| Naive (media móvil 3m) | 152.5 | 102.8 | 31.2% |
| Ridge (lineal regularizado) | 154.4 | 103.7 | 31.5% |
| **LightGBM (tuneado)** | **139.3** | **91.4** | **27.7%** |

Excluyendo el SKU con historia insuficiente (cold-start puro, 2-4 meses de vida): LightGBM baja a **MAE 81.1 / WMAPE 24.8%**.

Los hiperparámetros finales (`max_depth=3, num_leaves=7, min_child_samples=20, learning_rate=0.03`) surgieron de una búsqueda aleatoria de 60 combinaciones sobre las 3 ventanas de validación — la primera corrida con parámetros por defecto quedaba, de hecho, **por debajo** del naive (sobreajuste esperable con pocas filas de entrenamiento). Ese resultado intermedio se reporta con transparencia en el historial de decisiones antes de llegar al modelo final.

## 5. Diagnóstico de errores (el paso que más valor agregó)

En vez de aceptar el primer resultado, se investigó dónde se concentraba el error: **el 50.7% del error total provenía de solo 5 de 18 productos**. Dos causas distintas:

1. **Cold-start real**: un producto recién lanzado con arranque de ventas sin precedente — irreducible con la información disponible.
2. **Un producto establecido con una caída puntual de envíos**, investigada cruzando el número de facturas emitidas ese mes: la caída no era por falta de demanda (la venta al público siguió firme), sino porque el canal ya tenía stock acumulado muy por encima de lo normal, así que la empresa frenó la reposición ese mes. Este hallazgo motivó la feature `cobertura_stock`.

## 6. Significancia estadística y desagregado por canal

Un test de Wilcoxon pareado (LightGBM vs. Naive, por producto) **no dio significativo** (p > 0.4) — la ventaja agregada está traccionada por un grupo chico de SKUs de alto volumen, no es una mejora uniforme en las 18 series. Al desagregar por canal, **toda la mejora de LightGBM proviene del canal con señal de inventario/sell-through disponible**; en el otro canal, el modelo prácticamente empata con el naive. Esto llevó a reformular la conclusión final del proyecto de "el modelo gana" a algo más preciso y defendible: *"al menos tan bueno como el naive en el agregado, y significativamente mejor donde existe señal adicional"*.

## 7. Limitaciones conocidas

- Eventos sin precedente en el histórico (ej. la caída de reposición por sobre-stock) seguirán siendo difíciles de predecir para cualquier modelo entrenado solo con estos datos.
- Productos con menos de 3 meses de historia tienen error sustancialmente más alto; se evaluó (y se descartó, por rendir peor empíricamente) un enfoque de *forecasting por analogía* para estos casos.
- Validado a horizonte de 1 mes; no se testeó performance a horizontes más largos.

## Cómo ejecutarlo

```bash
pip install -r ../requirements.txt

# 1. Colocar el dataset propio (mismo esquema de columnas) en:
#    modelo_predictivo/data/dataset.xlsx

python 01_preparacion_datos.py       # limpieza y relleno de huecos internos en la serie
python 02_feature_engineering.py     # lags, rolling means, features sin leakage
python 03_entrenamiento_validacion.py # compara Naive / Ridge / LightGBM con validación walk-forward
python 04_prediccion_final.py        # reentrena con todo el histórico y predice el próximo mes
```

Cada script consume el `.pkl` que genera el anterior — correrlos en orden.

### Estructura de columnas esperada del dataset

El script `01_preparacion_datos.py` espera una hoja `Modelo a predecir` con las columnas: `zzNombre_corto` (producto), `canal_venta`, `anio_mes`, `unidades` (target), `unidades_sellout`, `stock_inicial`, `stock_final`, `zz_subcategoria`. Ajustar nombres de columnas según el dataset propio.
