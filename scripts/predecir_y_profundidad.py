import os
import cv2
import numpy as np
from ultralytics import YOLO
import json
import math

# Configuración por defecto
MODEL_PATH = os.path.join("modelos", "pesos", "best.pt")
INPUT_DIR = os.path.join("data", "tramos", "day2")
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)
PRED_DIR = os.path.join(OUTPUT_DIR, "predicciones")
os.makedirs(PRED_DIR, exist_ok=True)

def calcular_profundidad(area_bbox, ancho_img=4000, alto_img=3000, dist_ref=0.047):
    if area_bbox <= 0:
        return None
    area_total = ancho_img * alto_img
    ratio = area_bbox / area_total
    return dist_ref / math.sqrt(ratio)

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: No se encuentra el modelo en {MODEL_PATH}")
        print("Coloca tu archivo best.pt en modelos/pesos/")
        return

    if not os.path.exists(INPUT_DIR):
        print(f"Error: No se encuentra el directorio de imágenes en {INPUT_DIR}")
        return

    print(f"Cargando modelo desde {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)

    imagenes = sorted([f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    print(f"Se encontraron {len(imagenes)} imágenes para procesar.")

    detecciones_globales = {}
    depths_globales = {}
    counts_file = os.path.join(OUTPUT_DIR, "can_counts.txt")

    if os.path.exists(counts_file):
        os.remove(counts_file)

    for idx, img_name in enumerate(imagenes):
        img_path = os.path.join(INPUT_DIR, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        results = model.predict(source=img_path, conf=0.5, iou=0.2, imgsz=416, verbose=False)
        
        dets_imagen = []
        depths_lista = []

        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    w = x2 - x1
                    h = y2 - y1
                    area = w * h
                    
                    prof = calcular_profundidad(area)
                    if prof and 0.1 < prof < 10.0:
                        depths_lista.append(prof)

                    dets_imagen.append({
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "confidence": conf,
                        "area": float(area),
                        "depth": prof
                    })

        prof_final = max(depths_lista) if depths_lista else None

        detecciones_globales[img_name] = {
            "count": len(dets_imagen),
            "detections": dets_imagen,
            "final_depth": prof_final
        }

        if prof_final:
            depths_globales[img_name] = prof_final

        # Dibujar cajas en la imagen
        for i, d in enumerate(dets_imagen, 1):
            x1, y1, x2, y2 = map(int, d['bbox'])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            txt = f"Lata {i}"
            if d['depth']:
                txt += f" {d['depth']:.1f}m"
            cv2.putText(img, txt, (x1, max(25, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        if prof_final:
            cv2.putText(img, f"Prof: {prof_final:.2f}m", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
        cv2.putText(img, f"Latas: {len(dets_imagen)}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)

        cv2.imwrite(os.path.join(PRED_DIR, f"pred_{img_name}"), img)

        with open(counts_file, "a") as f:
            f.write(f"{img_name},{len(dets_imagen)}\n")

        if idx % 10 == 0:
            print(f"Procesadas {idx}/{len(imagenes)} imágenes...")

    # Guardar JSONs finales
    with open(os.path.join(OUTPUT_DIR, "detections.json"), "w") as f:
        json.dump(detecciones_globales, f, indent=2)

    with open(os.path.join(OUTPUT_DIR, "depths.json"), "w") as f:
        json.dump({"raw_depths": depths_globales}, f, indent=2)

    print(f"¡Proceso completado! Resultados guardados en {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
