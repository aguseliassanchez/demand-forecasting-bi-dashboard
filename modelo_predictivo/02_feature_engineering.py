"""
FASE 2 - Feature engineering
=============================
Construye las variables predictoras respetando la regla de no-leakage:
ninguna columna del MISMO mes que se predice puede usarse si no estaría
disponible en el momento real de la predicción. Por eso unidades_sellout,
stock_inicial y stock_final se usan siempre rezagadas (lag), nunca en su
valor contemporáneo.

Features construidas:
- unidades_lag1 / lag2 / lag3: historia reciente del target.
- unidades_rollmean3: media móvil de 3 meses (usando shift(1) antes del
  rolling, para no incluir el mes actual).
- sellout_lag1, stock_inicial_lag1, stock_final_lag1: solo tienen valor
  real para canal Canal B2B (retail partner); en canal D2C quedan NaN de forma consistente
  con la estructura original de los datos.
- cobertura_stock = stock_inicial_lag1 / sellout promedio reciente:
  agregada tras el análisis de error (caso de un SKU establecido en Canal B2B (retail partner), mayo-2026:
  caída de envíos explicada por sobre-stock del cliente, no por falta de
  demanda). Captura la dinámica de reposición basada en inventario.
- mes_de_vida: antigüedad de la serie producto-canal (para el problema
  de productos nuevos / cold-start, ej. SKU_NUEVO).
- mes_num: estacionalidad (mes calendario).
- canal_venta, zz_subcategoria: categóricas.

Los productos con historia corta (cold-start) generan NaN en sus primeros
lags. Decisión tomada con el usuario: NO se excluyen del training, se
dejan los NaN para que LightGBM los maneje nativamente.

Input:  panel_full.pkl (salida de 01_preparacion_datos.py)
Output: panel_features.pkl
"""

import pandas as pd
import numpy as np

INPUT_PATH = 'panel_full.pkl'
OUTPUT_PATH = 'panel_features.pkl'

FEATURE_COLS_NUM = [
    'unidades_lag1', 'unidades_lag2', 'unidades_lag3', 'unidades_rollmean3',
    'sellout_lag1', 'stock_inicial_lag1', 'stock_final_lag1',
    'cobertura_stock', 'mes_de_vida', 'mes_num',
]
FEATURE_COLS_CAT = ['canal_venta', 'zz_subcategoria']


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['zzNombre_corto', 'canal_venta', 'anio_mes']).reset_index(drop=True)
    grp = df.groupby(['zzNombre_corto', 'canal_venta'])

    # Lags del target
    for lag in [1, 2, 3]:
        df[f'unidades_lag{lag}'] = grp['unidades'].shift(lag)

    # Media móvil de 3 meses, sin incluir el mes actual (shift(1) antes de rolling)
    df['unidades_rollmean3'] = df.groupby(['zzNombre_corto', 'canal_venta'])['unidades'] \
        .transform(lambda s: s.shift(1).rolling(3).mean())

    # Lags de sellout y stock (relevantes solo para Canal B2B (retail partner))
    df['sellout_lag1'] = grp['unidades_sellout'].shift(1)
    df['stock_inicial_lag1'] = grp['stock_inicial'].shift(1)
    df['stock_final_lag1'] = grp['stock_final'].shift(1)

    # Cobertura de stock = inventario disponible / ritmo reciente de venta al público
    df['sellout_rollmean3'] = df.groupby(['zzNombre_corto', 'canal_venta'])['unidades_sellout'] \
        .transform(lambda s: s.shift(1).rolling(3).mean())
    denom = df['sellout_rollmean3'].where(df['sellout_rollmean3'] > 1)  # evita div/0 y ratios absurdos
    df['cobertura_stock'] = df['stock_inicial_lag1'] / denom

    # Antigüedad y estacionalidad
    df['mes_de_vida'] = grp.cumcount() + 1
    df['mes_num'] = df['anio_mes'].dt.month

    # Categóricas (LightGBM las toma nativas)
    df['canal_venta'] = df['canal_venta'].astype('category')
    df['zz_subcategoria'] = df['zz_subcategoria'].astype('category')
    df['zzNombre_corto'] = df['zzNombre_corto'].astype('category')

    return df


if __name__ == '__main__':
    df = pd.read_pickle(INPUT_PATH)
    df = construir_features(df)
    df.to_pickle(OUTPUT_PATH)

    print(f'Shape final: {df.shape}')
    print('NaNs por columna (esperado en primeros meses de cada serie):')
    print(df[FEATURE_COLS_NUM].isna().sum())
    print(f'Guardado en {OUTPUT_PATH}')
