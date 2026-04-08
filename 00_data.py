import pandas as pd
import numpy as np
import os

# 1. Fijar la semilla para que SIEMPRE genere los mismos datos (Fijo, no random)
np.random.seed(42)

# 2. Configurar la jerarquía (10 Clientes, 2 Almacenes por cliente, 5 Productos por almacén)
# Total: 100 series de tiempo (unique_ids)
clientes = [str(i) for i in range(10)]
almacenes = ['1', '2']
productos = [str(1000 + i) for i in range(5)]

unique_ids = [f"{c}-{w}-{p}" for c in clientes for w in almacenes for p in productos]

# 3. Configurar las fechas (Desde julio 2020 hasta el 1 de enero de 2024)
# Así el pronóstico de 13 semanas caerá exactamente en 2024 como en tu código.
fechas = pd.date_range(start='2020-07-06', end='2024-01-01', freq='W-MON')

# 4. Crear todas las combinaciones posibles de ID y Fecha (MultiIndex)
idx = pd.MultiIndex.from_product([unique_ids, fechas], names=['unique_id', 'ds'])
df = pd.DataFrame(index=idx).reset_index()

# 5. Generar demanda realista con estacionalidad de 52 semanas y ruido
# Le damos a cada producto un nivel de venta "base"
base_demands = {uid: np.random.uniform(0.5, 8.0) for uid in unique_ids}
df['base'] = df['unique_id'].map(base_demands)

# Agregamos un patrón estacional (ondas sinusoidales basadas en la semana del año)
df['week'] = df['ds'].dt.isocalendar().week
df['seasonality'] = np.sin(df['week'] * (2 * np.pi / 52)) * (df['base'] * 0.6)

# Calculamos el valor esperado (lambda) y evitamos números negativos
df['lambda'] = (df['base'] + df['seasonality']).clip(lower=0.1)

# Usamos la distribución de Poisson para generar enteros (0.0, 1.0, 5.0, etc.)
# Esto simula a la perfección la demanda de retail/almacenes (intermitente)
df['y'] = np.random.poisson(df['lambda']).astype(float)

# 6. Limpiar el DataFrame para dejar solo lo que StatsForecast necesita
df = df[['unique_id', 'ds', 'y']]

# 7. Guardar el archivo en formato Parquet (como lo pide tu script)
# Crearemos la carpeta '../data_prepared/' si no existe
output_dir = '../data_prepared'
os.makedirs(output_dir, exist_ok=True)

file_path = f'{output_dir}/df.parquet'
df.to_parquet(file_path, index=False)

print(f"Dataset creado exitosamente con {len(df)} filas y {df['unique_id'].nunique()} series únicas.")
print(f"Guardado en: {file_path}")
print("\nPrimeras 5 filas:")
print(df.head())
