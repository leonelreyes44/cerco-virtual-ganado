"""Compara YOLO11n entrenado sin sintéticas (v1) y con sintéticas (v2) sobre los mismos conjuntos.

Conjuntos: prueba real (27), escena nueva real (10) y prueba sintética (imágenes generadas que no se
usaron para entrenar). Además de las métricas de comparar_modelos.py, cuenta los distractores
confundidos con vaca: objetos reales `otro_animal` cubiertos (IoU >= 0,5) por una predicción `vaca`
con confianza >= 0,5. Es la falsa alarma que importa para el cerco.

Uso:
    python evaluar_v1_v2.py <datos_yolo_v2> <salida.json> nombre=pesos.pt [nombre=pesos.pt ...]
"""
import json
import sys
from pathlib import Path

import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from comparar_modelos import Envoltura, evaluar, leer_conjunto


def confusiones(env, datos):
    total, confundidos = 0, 0
    for d in datos:
        p = env.predecir(d["img"])
        k = (p["scores"] >= 0.5) & (p["labels"] == 1)
        reales_otro = d["boxes"][d["labels"] == 2]
        total += len(reales_otro)
        if len(reales_otro) and k.any():
            confundidos += int((box_iou(reales_otro, p["boxes"][k]).max(dim=1).values >= 0.5).sum())
    return total, confundidos


def main(dir_v2, salida, *modelos):
    conjuntos = {n: leer_conjunto(dir_v2, p) for n, p in
                 (("prueba", "test"), ("escena_nueva", "escena_nueva"), ("prueba_sintetica", "prueba_sintetica"))}
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for m in modelos:
        nombre, pesos = m.split("=", 1)
        env = Envoltura(nombre, YOLO(pesos), True, pesos).a(dispositivo)
        res[nombre] = {}
        for cj, datos in conjuntos.items():
            r = evaluar(env, datos)
            r.pop("por_imagen")
            tot, conf = confusiones(env, datos)
            r["distractores"], r["distractores_como_vaca"] = tot, conf
            res[nombre][cj] = r
            v = r["conteo_por_clase"]["vaca"]
            print(f"{nombre:>10} | {cj:<16} | mAP50 {r['map50']:.3f} | mAP {r['map']:.3f} | "
                  f"aciertos {r['aciertos']}/{r['reales']} FP {r['fp']} | vaca {v['aciertos']}/{v['reales']} "
                  f"FP {v['fp']} | distractores como vaca {conf}/{tot}", flush=True)
    Path(salida).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", salida)


if __name__ == "__main__":
    main(*sys.argv[1:])
