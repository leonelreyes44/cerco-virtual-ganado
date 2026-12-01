"""Ajuste fino de YOLO11n (preentrenado en COCO) con el dataset propio del cerco virtual.

Uso:
    python entrenar_yolo.py <datos.yaml> <dir_salida> [epocas]
"""
import shutil
import sys
import time
import pathlib

from ultralytics import YOLO


def main(datos, dir_salida, epocas=60):
    dir_salida = pathlib.Path(dir_salida).resolve()   # ruta absoluta: Ultralytics manda las relativas a runs/detect/
    modelo = YOLO("yolo11n.pt")                      # 2,6 M parámetros, preentrenado en COCO (80 clases)
    inicio = time.time()
    modelo.train(data=datos, epochs=int(epocas), imgsz=640, batch=16, seed=42, deterministic=True,
                 patience=25, project=str(dir_salida), name="yolo11n_cerco", exist_ok=True,
                 workers=2, plots=True, verbose=False)
    print(f"Entrenamiento: {time.time() - inicio:.0f} s")
    mejor = dir_salida / "yolo11n_cerco" / "weights" / "best.pt"
    shutil.copy2(mejor, dir_salida / "yolo11n_cerco_best.pt")
    print("Mejores pesos:", dir_salida / "yolo11n_cerco_best.pt")


if __name__ == "__main__":
    main(*sys.argv[1:4])
