import os
import json
import pandas as pd
import folium
from folium.plugins import HeatMap

OUTPUT_DIR = "outputs"

def main():
    counts_path = os.path.join(OUTPUT_DIR, "can_counts.txt")
    depths_path = os.path.join(OUTPUT_DIR, "depths.json")
    coords_path = os.path.join(OUTPUT_DIR, "lineal_global.json")

    if not os.path.exists(counts_path) or not os.path.exists(coords_path):
        print("Error: Faltan archivos de conteo o coordenadas. Ejecuta primero la predicción y la interpolación.")
        return

    print("Generando mapas de calor de contaminación...")
    counts_df = pd.read_csv(counts_path, header=None, names=["image", "count"])
    
    with open(coords_path, "r") as f:
        coords = json.load(f)

    depths = {}
    if os.path.exists(depths_path):
        with open(depths_path, "r") as f:
            depths_data = json.load(f)
            depths = depths_data.get("raw_depths", {})

    points = []
    for _, row in counts_df.iterrows():
        img = row["image"]
        cnt = row["count"]
        if cnt > 0 and img in coords:
            lat = coords[img]["lat"]
            lon = coords[img]["lon"]
            for _ in range(int(cnt)):
                points.append([lat, lon])

    if not points:
        print("No hay puntos válidos para el mapa.")
        return

    center = [points[0][0], points[0][1]]
    m = folium.Map(location=center, zoom_start=16)
    HeatMap(points, radius=15, blur=10).add_to(m)

    map_path = os.path.join(OUTPUT_DIR, "density_heatmap.html")
    m.save(map_path)
    print(f"Mapa de densidad guardado en {map_path}")

if __name__ == "__main__":
    main()
