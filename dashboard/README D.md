# Dashboard comercial (Power BI)

Dashboard de 4 páginas para un gerente comercial, construido sobre datos de facturación (tipo factura/nota de crédito), clientes y catálogo de productos.

> El archivo `.pbix` no está incluido en este repo porque el modelo de datos de Power BI embebe una copia completa del dataset original (confidencial). Este README documenta la arquitectura, el modelo de datos y las medidas DAX para que el enfoque sea reproducible contra cualquier dataset con estructura similar.

## Modelo de datos: esquema estrella

- **Tabla de hechos**: facturas y notas de crédito, con `tipo` (Invoice/Credit_note), `code` (producto), `customer_id`, `date`, `quantity`, `price`, `subtotal`, `canal_venta`.
- **Dimensión Clientes**: relacionada por id de cliente. Incluye geografía y una métrica de frecuencia de compra ya calculada por el origen de datos.
- **Dimensión Productos**: relacionada por código de producto. Incluye subcategoría, marca, ciclo de vida.
- **Dimensión Calendario**: tabla de fechas generada con DAX, marcada como tabla de fechas para habilitar funciones de time intelligence.

### Hallazgo relevante del modelado: signo ya embebido en el dato

La columna de monto de la tabla de hechos **ya trae las notas de crédito en negativo** en el dato de origen — un error de diseño inicial fue aplicarles un cambio de signo manual adicional, duplicando el efecto y **inflando la facturación neta en vez de netearla correctamente**. La corrección fue trivial (`SUM()` directo, sin `IF`) pero el diagnóstico requirió comparar la cifra contra un cálculo de referencia en Python — un buen recordatorio de que toda medida de negocio debería validarse contra un número de control antes de darla por buena.

## Páginas

1. **Resumen Ejecutivo** — KPIs generales (facturación neta, % devoluciones, clientes activos, ticket promedio), tendencia mensual por canal, top productos y mix de facturación por canal.
2. **Productos** — ranking de productos por facturación, treemap por subcategoría, tabla de detalle con % de devolución por producto.
3. **Clientes y Geografía** — curva de Pareto de concentración de clientes, mapa geográfico, segmentación de la base de clientes por frecuencia de compra.
4. **Devoluciones y Calidad** — tendencia de devoluciones, desagregado por canal, ranking de productos por % de devolución.

## Medidas DAX principales

```dax
-- Facturación neta (el signo ya viene correcto desde el origen)
Facturación Neta = SUM('Datos Sell-In'[subtotal])

Facturación Bruta = 
CALCULATE(SUM('Datos Sell-In'[subtotal]), 'Datos Sell-In'[tipo] = "Invoice")

Notas de Crédito = 
CALCULATE(SUM('Datos Sell-In'[subtotal]), 'Datos Sell-In'[tipo] = "Credit_note")

% Devoluciones = DIVIDE([Notas de Crédito], [Facturación Bruta])

-- Contar documentos únicos, no líneas de detalle
Cantidad de Facturas = 
CALCULATE(DISTINCTCOUNT('Datos Sell-In'[number]), 'Datos Sell-In'[tipo] = "Invoice")
```

### Ranking robusto (patrón MINX/MAXX en vez de TOPN + SELECTEDVALUE)

`TOPN` combinado con `SELECTEDVALUE` resulta frágil ante empates (puede devolver más de una fila y romper el visual). El patrón usado en su lugar:

```dax
Cliente Top = 
VAR TablaConFacturacion = 
    ADDCOLUMNS(
        VALUES(Clientes[id]),          -- VALUES respeta el contexto de filtros; ALL(columna) NO
        "Fact", [Facturación Neta]
    )
VAR MejorValor = MAXX(TablaConFacturacion, [Fact])
VAR GanadoresEmpatados = FILTER(TablaConFacturacion, [Fact] = MejorValor)
RETURN MINX(GanadoresEmpatados, Clientes[Nombre])  -- desempata de forma determinística
```

Dos errores que este patrón evita, encontrados durante el desarrollo:
- **`ALL(Tabla[columna])` solo limpia filtros de esa columna puntual** — si el visual agrupa por otra columna de la misma tabla, ese filtro sigue activo y el ranking compara cada fila contra sí misma. La corrección es usar `ALL(Tabla)` (la tabla completa) cuando se necesita un ranking verdaderamente global.
- **`DIVIDE(x, 0)` devuelve `BLANK`, no `0`** — y `BLANK` se ordena como el valor más chico posible en DAX. Para rankings ascendentes (ej. "peor producto"), esto puede hacer que un caso sin datos (en vez del peor caso real) gane el ranking. Se resuelve forzando `0` con el tercer parámetro de `DIVIDE(a, b, 0)`.

### Consistencia de signo en visualizaciones

Las medidas de negocio (devoluciones) se mantienen en negativo para el cálculo de neteo, pero se expone una versión positiva explícita para gráficos, en vez de mezclar signos entre visuales de la misma página:

```dax
% Devoluciones (Positivo) = -[% Devoluciones]
```

## Análisis destacados

- **Concentración de clientes**: el 5.6% de la base de clientes explica el 80% de la facturación (curva de Pareto) — bastante más concentrado que la regla general 80/20.
- **Segmentación por frecuencia de compra**: una porción mayoritaria de la base de clientes registra una sola compra — hallazgo relevante para estrategias de retención.
