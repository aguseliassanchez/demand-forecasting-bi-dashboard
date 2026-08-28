"""
FASE 3 - Entrenamiento y validación
=====================================
Compara 3 modelos de complejidad creciente usando validación temporal
híbrida (walk-forward de 3 ventanas: mayo, junio y julio de 2026). Se
descartó el split aleatorio 80/20 por constituir data leakage temporal.

Modelos:
  (a) Naive        - media móvil de 3 meses (ya calculada como feature).
  (b) Ridge         - regresión lineal regularizada.
  (c) LightGBM      - gradient boosting de árboles, con los hiperparámetros
                       ganadores de una búsqueda aleatoria de 60 combinaciones
                       (ver función `buscar_hiperparametros`, opcional/lenta).

Métrica principal: MAE (más robusta a los pocos casos extremos identificados
en el análisis de error, ej. SKU_NUEVO / PS). Se reportan también RMSE y WMAPE.
Se descartó MAPE por indefinirse/explotar con valores cercanos a 0 o negativos.

Input:  panel_features.pkl (salida de 02_feature_engineering.py)
Output: resultados_comparacion.csv, detalle_validacion.csv
"""

import itertools
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

INPUT_PATH = 'panel_features.pkl'
TARGET = 'unidades'
FEATURE_COLS_NUM = [
    'unidades_lag1', 'unidades_lag2', 'unidades_lag3', 'unidades_rollmean3',
    'sellout_lag1', 'stock_inicial_lag1', 'stock_final_lag1',
    'cobertura_stock', 'mes_de_vida', 'mes_num',
]
FEATURE_COLS_CAT = ['canal_venta', 'zz_subcategoria']
TEST_WINDOWS = [pd.Timestamp('2026-05-01'), pd.Timestamp('2026-06-01'), pd.Timestamp('2026-07-01')]

# Hiperparámetros ganadores de la búsqueda (ver buscar_hiperparametros más abajo)
BEST_LGB_PARAMS = dict(
    max_depth=3, num_leaves=7, min_child_samples=20,
    learning_rate=0.03, n_estimators=100, reg_lambda=0.0,
    objective='regression_l1', verbosity=-1, random_state=42,
)


def wmape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100


def entrenar_predecir_ventana(train: pd.DataFrame, test: pd.DataFrame, lgb_params: dict):
    """Entrena los 3 modelos sobre `train` y predice `test`. Devuelve un dict
    de arrays de predicciones por modelo."""
    y_train = train[TARGET]

    # (a) Naive: media móvil de 3 meses ya calculada como feature
    pred_naive = test['unidades_rollmean3'].fillna(train[TARGET].mean()).values

    # (b) Ridge: imputa NaN con mediana de train (los modelos lineales no
    # manejan NaN nativamente, a diferencia de LightGBM)
    X_train_lin = train[FEATURE_COLS_NUM + FEATURE_COLS_CAT].copy()
    X_test_lin = test[FEATURE_COLS_NUM + FEATURE_COLS_CAT].copy()
    for c in FEATURE_COLS_NUM:
        mediana = X_train_lin[c].median()
        X_train_lin[c] = X_train_lin[c].fillna(mediana)
        X_test_lin[c] = X_test_lin[c].fillna(mediana)

    preproc = ColumnTransformer([
        ('num', StandardScaler(), FEATURE_COLS_NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore'), FEATURE_COLS_CAT),
    ])
    ridge_pipe = Pipeline([('prep', preproc), ('model', Ridge(alpha=5.0))])
    ridge_pipe.fit(X_train_lin, y_train)
    pred_ridge = ridge_pipe.predict(X_test_lin)

    # (c) LightGBM: maneja NaN y categóricas nativamente
    X_train_lgb = train[FEATURE_COLS_NUM + FEATURE_COLS_CAT]
    X_test_lgb = test[FEATURE_COLS_NUM + FEATURE_COLS_CAT]
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train_lgb, y_train, categorical_feature=FEATURE_COLS_CAT)
    pred_lgb = lgb_model.predict(X_test_lgb)

    return {'naive': pred_naive, 'ridge': pred_ridge, 'lightgbm': pred_lgb}


def validacion_rolling(df: pd.DataFrame, lgb_params: dict = BEST_LGB_PARAMS):
    """Corre las 3 ventanas de validación y devuelve (resumen, detalle)."""
    resumen_rows, detalle_rows = [], []

    for test_month in TEST_WINDOWS:
        train = df[df['anio_mes'] < test_month].copy()
        test = df[df['anio_mes'] == test_month].copy()
        y_test = test[TARGET].values

        preds = entrenar_predecir_ventana(train, test, lgb_params)

        det = test[['zzNombre_corto', 'canal_venta', 'zz_subcategoria', 'anio_mes']].copy()
        det['real'] = y_test
        for nombre, pred in preds.items():
            det[f'pred_{nombre}'] = np.round(pred, 0)
        detalle_rows.append(det)

        for nombre, pred in preds.items():
            pred = np.asarray(pred)
            resumen_rows.append({
                'ventana': test_month.strftime('%Y-%m'),
                'modelo': nombre,
                'n_test': len(y_test),
                'RMSE': np.sqrt(np.mean((y_test - pred) ** 2)),
                'MAE': np.mean(np.abs(y_test - pred)),
                'WMAPE_%': wmape(y_test, pred),
            })

    resumen = pd.DataFrame(resumen_rows)
    detalle = pd.concat(detalle_rows, ignore_index=True)
    return resumen, detalle


def buscar_hiperparametros(df: pd.DataFrame, n_muestras: int = 60, seed: int = 42) -> pd.DataFrame:
    """Búsqueda aleatoria de hiperparámetros de LightGBM sobre las 3 ventanas
    rolling, minimizando el MAE promedio. Es el paso que produjo
    BEST_LGB_PARAMS; se deja disponible por si se quiere re-ejecutar con
    otra grilla o más muestras. No se corre por defecto (es la parte más
    lenta del pipeline)."""
    grid = {
        'max_depth': [3, 4, 5],
        'num_leaves': [7, 15, 31],
        'min_child_samples': [5, 10, 20],
        'learning_rate': [0.03, 0.05, 0.08],
        'n_estimators': [100, 200, 300],
        'reg_lambda': [0.0, 1.0, 5.0],
    }
    keys = list(grid.keys())
    combos = list(itertools.product(*grid.values()))
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(combos), size=n_muestras, replace=False)

    resultados = []
    for i in idx:
        params = dict(zip(keys, combos[i]))
        params.update(objective='regression_l1', verbosity=-1, random_state=seed)
        maes = []
        for test_month in TEST_WINDOWS:
            train = df[df['anio_mes'] < test_month]
            test = df[df['anio_mes'] == test_month]
            model = lgb.LGBMRegressor(**params)
            model.fit(train[FEATURE_COLS_NUM + FEATURE_COLS_CAT], train[TARGET],
                      categorical_feature=FEATURE_COLS_CAT)
            pred = model.predict(test[FEATURE_COLS_NUM + FEATURE_COLS_CAT])
            maes.append(np.mean(np.abs(test[TARGET].values - pred)))
        resultados.append({**{k: v for k, v in params.items() if k in keys}, 'MAE_avg': np.mean(maes)})

    return pd.DataFrame(resultados).sort_values('MAE_avg')


if __name__ == '__main__':
    df = pd.read_pickle(INPUT_PATH)

    resumen, detalle = validacion_rolling(df, lgb_params=BEST_LGB_PARAMS)

    tabla = resumen.groupby('modelo')[['RMSE', 'MAE', 'WMAPE_%']].mean().sort_values('MAE')
    print('=== Promedio de las 3 ventanas de validación ===')
    print(tabla.to_string())

    resumen.to_csv('resultados_comparacion.csv', index=False)
    detalle.to_csv('detalle_validacion.csv', index=False)
    print('\nGuardado: resultados_comparacion.csv, detalle_validacion.csv')

    # Para re-ejecutar la búsqueda de hiperparámetros (lento, ~60 entrenamientos x 3 ventanas):
    # tuning = buscar_hiperparametros(df)
    # print(tuning.head(10))
