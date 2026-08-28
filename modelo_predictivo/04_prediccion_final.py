"""
FASE 4 - Modelo final y predicción hacia adelante
====================================================
Reentrena LightGBM (con los hiperparámetros ganadores de la fase 3) usando
TODO el histórico disponible (ya no se reserva ventana de test: en
producción, una vez validada la metodología, se usa toda la información
para el modelo que efectivamente va a predecir el futuro).

Construye a mano la fila de features del próximo mes no observado
(agosto 2026) para cada combinación producto-canal, replicando exactamente
la misma lógica de lags que en el entrenamiento (para no introducir
inconsistencias entre features de train y de predicción), y genera la
predicción final.

Input:  panel_features.pkl (salida de 02_feature_engineering.py)
Output: modelo_final_lgb.pkl, prediccion_agosto2026.csv
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

INPUT_PATH = 'panel_features.pkl'
TARGET = 'unidades'
FEATURE_COLS_NUM = [
    'unidades_lag1', 'unidades_lag2', 'unidades_lag3', 'unidades_rollmean3',
    'sellout_lag1', 'stock_inicial_lag1', 'stock_final_lag1',
    'cobertura_stock', 'mes_de_vida', 'mes_num',
]
FEATURE_COLS_CAT = ['canal_venta', 'zz_subcategoria']

BEST_LGB_PARAMS = dict(
    max_depth=3, num_leaves=7, min_child_samples=20,
    learning_rate=0.03, n_estimators=100, reg_lambda=0.0,
    objective='regression_l1', verbosity=-1, random_state=42,
)

PROXIMO_MES = pd.Timestamp('2026-08-01')  # primer mes fuera de la muestra


def entrenar_modelo_final(df: pd.DataFrame) -> lgb.LGBMRegressor:
    X = df[FEATURE_COLS_NUM + FEATURE_COLS_CAT]
    y = df[TARGET]
    model = lgb.LGBMRegressor(**BEST_LGB_PARAMS)
    model.fit(X, y, categorical_feature=FEATURE_COLS_CAT)
    return model


def construir_fila_prediccion(df: pd.DataFrame, proximo_mes: pd.Timestamp) -> pd.DataFrame:
    """Para cada producto-canal, arma la fila de features correspondiente al
    mes siguiente al último dato disponible, usando la misma lógica de
    lags/rolling que en el entrenamiento (fase 2), pero evaluada 'a mano'
    porque ese mes todavía no existe como fila en el panel."""
    rows = []
    for (prod, canal), g in df.groupby(['zzNombre_corto', 'canal_venta'], observed=True):
        g = g.sort_values('anio_mes')
        n = len(g)

        lag1 = g['unidades'].iloc[-1] if n >= 1 else np.nan
        lag2 = g['unidades'].iloc[-2] if n >= 2 else np.nan
        lag3 = g['unidades'].iloc[-3] if n >= 3 else np.nan
        rollmean3 = g['unidades'].tail(3).mean() if n >= 3 else np.nan

        sellout_lag1 = g['unidades_sellout'].iloc[-1] if n >= 1 else np.nan
        stock_inicial_lag1 = g['stock_inicial'].iloc[-1] if n >= 1 else np.nan
        stock_final_lag1 = g['stock_final'].iloc[-1] if n >= 1 else np.nan

        sellout_rollmean3 = g['unidades_sellout'].tail(3).mean() if n >= 3 else np.nan
        cobertura = (stock_inicial_lag1 / sellout_rollmean3
                     if (sellout_rollmean3 and sellout_rollmean3 > 1) else np.nan)

        rows.append({
            'zzNombre_corto': prod, 'canal_venta': canal,
            'zz_subcategoria': g['zz_subcategoria'].iloc[-1],
            'anio_mes': proximo_mes,
            'unidades_lag1': lag1, 'unidades_lag2': lag2, 'unidades_lag3': lag3,
            'unidades_rollmean3': rollmean3, 'sellout_lag1': sellout_lag1,
            'stock_inicial_lag1': stock_inicial_lag1, 'stock_final_lag1': stock_final_lag1,
            'cobertura_stock': cobertura, 'mes_de_vida': n + 1, 'mes_num': proximo_mes.month,
        })

    fut = pd.DataFrame(rows)
    fut['canal_venta'] = fut['canal_venta'].astype('category')
    fut['zz_subcategoria'] = fut['zz_subcategoria'].astype('category')
    return fut


if __name__ == '__main__':
    df = pd.read_pickle(INPUT_PATH)

    modelo_final = entrenar_modelo_final(df)
    joblib.dump(modelo_final, 'modelo_final_lgb.pkl')

    fut = construir_fila_prediccion(df, PROXIMO_MES)
    X_fut = fut[FEATURE_COLS_NUM + FEATURE_COLS_CAT]
    fut['unidades_predicho'] = np.round(modelo_final.predict(X_fut), 0)

    salida = fut[['zzNombre_corto', 'canal_venta', 'zz_subcategoria', 'anio_mes', 'unidades_predicho']]
    salida = salida.sort_values(['zz_subcategoria', 'zzNombre_corto', 'canal_venta'])
    salida.to_csv('prediccion_agosto2026.csv', index=False)

    print(salida.to_string(index=False))
    print(f'\nTotal unidades predichas ({PROXIMO_MES:%Y-%m}): {int(salida["unidades_predicho"].sum()):,}')

    # Importancia de variables del modelo final
    imp = pd.Series(modelo_final.feature_importances_,
                     index=FEATURE_COLS_NUM + FEATURE_COLS_CAT).sort_values(ascending=False)
    print('\n=== Feature importance ===')
    print(imp.to_string())
