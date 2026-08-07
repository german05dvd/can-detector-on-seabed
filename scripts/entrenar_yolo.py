import os
import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo YOLOv8 para detección de latas submarinas")
    parser.add_argument("--data", default="latas.yaml", help="Ruta al archivo yaml de configuración")
    parser.add_argument("--epochs", type=int, default=100, help="Número de épocas")
    parser.add_argument("--batch", type=int, default=16, help="Tamaño del batch")
    parser.add_argument("--imgsz", type=int, default=416, help="Tamaño de imagen")
    args = parser.parse_args()

    print("Cargando modelo base YOLOv8n...")
    model = YOLO("yolov8n.pt")

    print("Iniciando entrenamiento...")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        name="latas_yolov8_run",
        patience=10,
        plots=True,
        save=True
    )
    print("¡Entrenamiento finalizado con éxito!")

if __name__ == "__main__":
    main()
