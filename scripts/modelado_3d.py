import os
import json
import numpy as np
import plotly.graph_objects as go
from scipy.interpolate import griddata

OUTPUT_DIR = "outputs"

def main():
    coords_path = os.path.join(OUTPUT_DIR, "lineal_global.json")
    depths_path = os.path.join(OUTPUT_DIR, "depths.json")

    if not os.path.exists(coords_path) or not os.path.exists(depths_path):
        print("Error: Faltan coordenadas o profundidades para el modelado 3D.")
        return

    print("Construyendo modelo 3D del fondo marino...")
    with open(coords_path, "r") as f:
        coords = json.load(f)

    with open(depths_path, "r") as f:
        depths_data = json.load(f)
        depths = depths_data.get("raw_depths", {})

    x_vals, y_vals, z_vals = [], [], []
    for img, depth in depths.items():
        if img in coords and coords[img].get("lat") is not None:
            # Aproximación métrica local desde grados
            lon = coords[img]["lon"]
            lat = coords[img]["lat"]
            x_vals.append(lon * 111320 * math_cos(lat))
            y_vals.append(lat * 111320)
            z_vals.append(-float(depth))

    if len(x_vals) < 3:
        print("Puntos insuficientes para la superficie 3D.")
        return

    # Normalizar centro
    x_arr = np.array(x_vals) - np.mean(x_vals)
    y_arr = np.array(y_vals) - np.mean(y_vals)
    z_arr = np.array(z_vals)

    xi = np.linspace(x_arr.min(), x_arr.max(), 50)
    yi = np.linspace(y_arr.min(), y_arr.max(), 50)
    X, Y = np.meshgrid(xi, yi)
    Z = griddata((x_arr, y_arr), z_arr, (X, Y), method="cubic")
    Z_nearest = griddata((x_arr, y_arr), z_arr, (X, Y), method="nearest")
    Z = np.where(np.isnan(Z), Z_nearest, Z)

    fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z, colorscale="Viridis")])
    fig.update_layout(
        title="Modelo 3D del Fondo Marino - Bacuranao",
        scene=dict(
            xaxis_title="Eje X (m)",
            yaxis_title="Eje Y (m)",
            zaxis_title="Profundidad (m)"
        )
    )

    out_path = os.path.join(OUTPUT_DIR, "seabed_surface.html")
    fig.write_html(out_path)
    print(f"Modelo 3D guardado en {out_path}")

def math_cos(lat):
    import math
    return math.cos(math.radians(lat))

if __name__ == "__main__":
    main()
