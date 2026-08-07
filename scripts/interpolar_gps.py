import os
import json
import math
from datetime import datetime
import numpy as np
from scipy.interpolate import interp1d

METADATA_PATH = os.path.join("data", "tramos", "metadata.json")
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    return c * 6371000

def main():
    if not os.path.exists(METADATA_PATH):
        print(f"Aviso: No se encuentra {METADATA_PATH}. Coloca tu archivo de metadatos con las marcas de tiempo y GPS.")
        # Generar un archivo de ejemplo vacío o salir
        return

    print("Cargando metadatos para interpolación GPS...")
    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    # Filtrar fotos con GPS válido
    gps_photos = []
    for fname, data in metadata.items():
        if data.get("GPS_lat") is not None and data.get("GPS_lon") is not None:
            gps_photos.append((data["date_time_original"], data["GPS_lat"], data["GPS_lon"]))

    if len(gps_photos) < 2:
        print("Error: Se necesitan al menos 2 puntos GPS para interpolar.")
        return

    gps_photos.sort(key=lambda x: x[0])
    times = [datetime.strptime(p[0], "%Y:%m:%d %H:%M:%S").timestamp() for p in gps_photos]
    lats = [p[1] for p in gps_photos]
    lons = [p[2] for p in gps_photos]

    f_lat = interp1d(times, lats, kind="linear", fill_value="extrapolate")
    f_lon = interp1d(times, lons, kind="linear", fill_value="extrapolate")

    resultados_coordenadas = {}
    for fname, data in metadata.items():
        t_obj = datetime.strptime(data["date_time_original"], "%Y:%m:%d %H:%M:%S").timestamp()
        lat_est = float(f_lat(t_obj))
        lon_est = float(f_lon(t_obj))

        resultados_coordenadas[fname] = {
            "lat": lat_est,
            "lon": lon_est,
            "original_lat": data.get("GPS_lat"),
            "original_lon": data.get("GPS_lon"),
            "date_time": data["date_time_original"]
        }

    out_path = os.path.join(OUTPUT_DIR, "lineal_global.json")
    with open(out_path, "w") as f:
        json.dump(resultados_coordenadas, f, indent=2)

    print(f"Interpolación completada. Coordenadas guardadas en {out_path}")

if __name__ == "__main__":
    main()
