"""Cerco virtual: detección con YOLO + regla de zona + alerta + telemetría.

Para cada cuadro del video:
  1. YOLO detecta vacas y otros animales (confianza >= UMBRAL).
  2. Posproceso: solo la clase `vaca`; el punto de apoyo es el centro inferior de la caja (las patas).
  3. Regla de zona: el punto está dentro o fuera del polígono permitido (cv2.pointPolygonTest).
  4. Decisión: hay alerta si alguna vaca lleva fuera al menos N_CUADROS seguidos (evita alertas por
     un parpadeo del detector).
  5. Salida: video anotado (zona, cajas verdes o rojas, conteo, alerta) y un mensaje JSON por segundo,
     el mismo que la Raspberry Pi publicaría por MQTT al aplicativo web.

Uso:
    python cerco_virtual.py <pesos.pt> <video_entrada> <video_salida.mp4> <telemetria.jsonl> "<zona>"
    zona: puntos normalizados x,y separados por ';'  (p. ej. "0.2,0.3;0.8,0.3;0.8,0.9;0.2,0.9")
"""
import json
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

UMBRAL = 0.5          # confianza mínima de una detección
N_CUADROS = 5         # cuadros seguidos fuera de la zona para disparar la alerta
VERDE, ROJO, AMARILLO, GRIS = (60, 200, 60), (40, 40, 230), (0, 215, 255), (170, 170, 170)


def leer_zona(texto, ancho, alto):
    puntos = [tuple(map(float, p.split(","))) for p in texto.split(";")]
    return np.array([[int(x * ancho), int(y * alto)] for x, y in puntos], dtype=np.int32)


def dentro(zona, punto):
    return cv2.pointPolygonTest(zona.reshape(-1, 1, 2), (float(punto[0]), float(punto[1])), False) >= 0


def main(pesos, entrada, salida, telemetria, zona_txt, ancho_max=960):
    modelo = YOLO(pesos)
    nombres = modelo.names
    cap = cv2.VideoCapture(entrada)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    escritor, zona = None, None
    racha_fuera = 0                      # cuadros seguidos con al menos una vaca fuera
    n, t_modelo, mensajes = 0, 0.0, []
    max_vacas, cuadros_alerta = 0, 0

    while True:
        ok, cuadro = cap.read()
        if not ok:
            break
        alto, ancho = cuadro.shape[:2]
        if ancho > ancho_max:
            cuadro = cv2.resize(cuadro, (ancho_max, int(alto * ancho_max / ancho)))
            alto, ancho = cuadro.shape[:2]
        if zona is None:
            zona = leer_zona(zona_txt, ancho, alto)
            escritor = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))

        t0 = time.perf_counter()
        r = modelo.predict(cuadro, conf=UMBRAL, imgsz=640, verbose=False)[0]
        t_modelo += time.perf_counter() - t0

        capa = cuadro.copy()
        cv2.fillPoly(capa, [zona], (90, 160, 90))
        cuadro = cv2.addWeighted(capa, 0.18, cuadro, 0.82, 0)
        cv2.polylines(cuadro, [zona], True, VERDE, 2)

        vacas, fuera = 0, 0
        for caja, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, caja)
            clase = nombres[int(c)]
            if clase != "vaca":                              # filtro de clase: los demás animales no cuentan
                cv2.rectangle(cuadro, (x1, y1), (x2, y2), GRIS, 1)
                cv2.putText(cuadro, f"{clase} {s:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRIS, 1)
                continue
            vacas += 1
            patas = ((x1 + x2) // 2, y2)                     # centro inferior de la caja
            esta_dentro = dentro(zona, patas)
            fuera += not esta_dentro
            color = VERDE if esta_dentro else ROJO
            cv2.rectangle(cuadro, (x1, y1), (x2, y2), color, 2)
            cv2.circle(cuadro, patas, 5, color, -1)
            cv2.putText(cuadro, f"vaca {s:.2f} {'dentro' if esta_dentro else 'FUERA'}", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        racha_fuera = racha_fuera + 1 if fuera else 0
        alerta = racha_fuera >= N_CUADROS
        max_vacas, cuadros_alerta = max(max_vacas, vacas), cuadros_alerta + alerta

        cv2.rectangle(cuadro, (0, 0), (ancho, 34), (30, 30, 30), -1)
        cv2.putText(cuadro, f"Vacas: {vacas}   Dentro: {vacas - fuera}   Fuera: {fuera}", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if alerta:
            cv2.rectangle(cuadro, (0, alto - 40), (ancho, alto), ROJO, -1)
            cv2.putText(cuadro, "ALERTA: vaca fuera de la zona permitida", (10, alto - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        escritor.write(cuadro)

        if n % max(1, round(fps)) == 0:                      # un mensaje por segundo, como la telemetría IoT
            mensajes.append({"t_s": round(n / fps, 1), "vacas": vacas, "dentro": vacas - fuera,
                             "fuera": fuera, "alerta": bool(alerta)})
        n += 1

    cap.release()
    escritor.release()
    with open(telemetria, "w", encoding="utf-8") as f:
        for m in mensajes:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"{n} cuadros | modelo {1000 * t_modelo / max(n, 1):.1f} ms/cuadro | máx. vacas {max_vacas} | "
          f"cuadros con alerta {cuadros_alerta} | {len(mensajes)} mensajes de telemetría")


if __name__ == "__main__":
    main(*sys.argv[1:6])
