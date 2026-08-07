# Modelado del Fondo Marino mediante Análisis de Imágenes Subacuáticas y Detección de Objetos


## Introducción y motivación

La contaminación submarina suele ser invisible desde la superficie, lo que dificulta su cuantificación y la planificación de estrategias de limpieza. Este proyecto propone una metodología computacional para hacer visible lo invisible mediante:

1. **Detección y conteo automático de latas** utilizando un modelo YOLOv8 adaptado a entornos subacuáticos.
2. **Georreferenciación e interpolación de transectos** para relacionar las fotografías con coordenadas geográficas reales.
3. **Mapas de calor de densidad de contaminación** y un **modelo 3D exploratorio** del fondo marino integrando profundidad estimada.

---

## Estructura del proyecto

```text
proyecto/
├── latas.yaml                # Configuración del dataset para YOLOv8
├── requirements.txt          # Dependencias de Python
├── scripts/
│   ├── entrenar_yolo.py      # Entrenamiento del modelo
│   ├── predecir_y_profundidad.py # Inferencia, conteo y cálculo de profundidad
│   ├── interpolar_gps.py     # Estimación de coordenadas por transectos
│   ├── generar_mapas.py      # Creación de mapas de calor interactivos
│   └── modelado_3d.py        # Generación de superficie 3D con Plotly
├── data/
│   ├── datasets/             # Dataset YOLO (entrenamiento/validación)
│   └── tramos/               # Imágenes de campo y metadatos JSON
├── modelos/
│   └── pesos/                # Archivo best.pt del modelo entrenado
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
└── outputs/                  # Resultados generados (JSON, CSV, mapas HTML)
```

---

## Requisitos e instalación

Se recomienda utilizar un entorno virtual de Python (3.10 o superior):

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Guía de uso y ejecución

### 1. Colocación de modelos y datos
- Copia tu modelo entrenado `best.pt` dentro de `modelos/pesos/`.
- Coloca las imágenes del levantamiento de campo en `data/tramos/day2/` y el archivo `metadata.json` en `data/tramos/`.

### 2. Detección y estimación de profundidad
Ejecuta el script principal para procesar las imágenes, detectar las latas, calcular la profundidad basada en el tamaño aparente y exportar las estadísticas:

```bash
python scripts/predecir_y_profundidad.py
```
*Salidas principales:* `outputs/can_counts.txt`, `outputs/depths.json`, `outputs/detections.json` y la carpeta `outputs/predicciones/` con las imágenes anotadas.

### 3. Interpolación de coordenadas GPS
Para estimar la posición de las fotografías que carecen de coordenadas directas a lo largo del transecto:

```bash
python scripts/interpolar_gps.py
```
*Salida:* `outputs/lineal_global.json`

### 4. Generación de mapas de calor
Para visualizar la distribución espacial de los residuos detectados:

```bash
python scripts/generar_mapas.py
```
*Salida:* `outputs/density_heatmap.html` (abrir en cualquier navegador web).

### 5. Modelado 3D del fondo marino
Para construir la superficie tridimensional interactiva:

```bash
python scripts/modelado_3d.py
```
*Salida:* `outputs/seabed_surface.html`

---

## Ejecución con Docker

Si prefieres aislar el entorno mediante Docker y Docker Compose:

```bash
cd docker
docker-compose up --build
```

---

## Consideraciones sobre los datos

Por cuestiones de almacenamiento y privacidad, los datasets de entrenamiento (`data/datasets/`), las imágenes de campo y los pesos pesados (`modelos/pesos/best.pt`) no se incluyen en el repositorio. Deben descargarse desde el conjunto de datos publicado en Kaggle y organizarse según la estructura indicada en las carpetas correspondientes.
