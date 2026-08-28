"""
FASE 1 - Preparación de datos
==============================
- Carga la hoja "Modelo a predecir" del archivo original.
- Detecta y completa huecos INTERNOS en las series producto-canal (meses
  faltantes en medio de una serie ya iniciada, no al comienzo de vida del
  producto) rellenando con unidades=0 / unidades_sellout=0, asumiendo que
  la ausencia de factura implica cero ventas ese mes. stock_inicial y
  stock_final se dejan sin completar (NaN) para no inventar inventario.

Decisión tomada con el usuario: NO se reconstruye "unidades" desde la hoja
"Datos Sell-In" (la reconciliación no cerraba exacto, ~40-60% de match),
se usa la hoja "Modelo a predecir" tal cual como fuente de verdad del target.
Los valores negativos de "unidades" se mantienen sin modificar: se verificó
que para canal Canal B2B (retail partner) se cumple 100% la identidad contable
unidades = stock_final - stock_inicial + unidades_sellout, confirmando que
son devoluciones/ajustes reales, no errores de carga.

Input:  ruta al archivo .xlsx original (hoja "Modelo a predecir")
Output: panel_full.pkl  (panel producto x canal x mes, con huecos internos rellenados)
"""

import pandas as pd
import numpy as np

INPUT_XLSX = 'data/dataset.xlsx'  # colocar el dataset propio en la carpeta data/ (no incluido en este repo por confidencialidad)
OUTPUT_PATH = 'panel_full.pkl'


def cargar_hoja_modelo(path_xlsx: str) -> pd.DataFrame:
    xls = pd.ExcelFile(path_xlsx)
    df = xls.parse('Modelo a predecir')
    df['anio_mes'] = pd.to_datetime(df['anio_mes'])
    df['ym'] = df['anio_mes'].dt.to_period('M')
    return df


def completar_huecos_internos(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada combinación producto-canal, reindexa al rango completo de
    meses entre su primera y última aparición, y rellena los huecos
    encontrados en el medio con unidades=0 / sellout=0."""
    filled_rows = []
    for (prod, canal), g in df.groupby(['zzNombre_corto', 'canal_venta']):
        g = g.sort_values('ym')
        subcat = g['zz_subcategoria'].iloc[0]
        full_range = pd.period_range(g['ym'].min(), g['ym'].max(), freq='M')
        g_idx = g.set_index('ym').reindex(full_range)

        n_filled = g_idx['unidades'].isna().sum()
        if n_filled > 0:
            g_idx['unidades'] = g_idx['unidades'].fillna(0)
            g_idx['unidades_sellout'] = g_idx['unidades_sellout'].fillna(0)
            g_idx['zzNombre_corto'] = prod
            g_idx['canal_venta'] = canal
            g_idx['zz_subcategoria'] = subcat
            # stock_inicial / stock_final quedan NaN en las filas rellenadas

        g_idx = g_idx.reset_index().rename(columns={'index': 'ym'})
        filled_rows.append(g_idx)

    full = pd.concat(filled_rows, ignore_index=True)
    full['anio_mes'] = full['ym'].dt.to_timestamp()
    full = full.sort_values(['zzNombre_corto', 'canal_venta', 'anio_mes']).reset_index(drop=True)
    return full


if __name__ == '__main__':
    df = cargar_hoja_modelo(INPUT_XLSX)
    full = completar_huecos_internos(df)

    print(f'Filas originales: {len(df)} | Filas tras completar huecos: {len(full)}')
    print(f'Filas nuevas insertadas (huecos internos): {len(full) - len(df)}')

    full.to_pickle(OUTPUT_PATH)
    print(f'Guardado en {OUTPUT_PATH}')
