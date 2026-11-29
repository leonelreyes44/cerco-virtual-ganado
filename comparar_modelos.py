"""Compara YOLO, Faster R-CNN y Mask R-CNN sobre las mismas imágenes.

Métricas por modelo y conjunto (prueba del dataset propio y escena nueva):
  * mAP@0.5, mAP@0.75 y mAP@[.5:.95] de cajas (torchmetrics, igual que el laboratorio 2);
  * aciertos, falsos positivos y no detectados con confianza >= 0.5 e IoU >= 0.5
    (misma regla que contar_aciertos() del laboratorio 2);
  * tiempo medio por imagen en GPU y en CPU con 4 hilos (aproximación al borde);
  * parámetros y tamaño del archivo de pesos.

Uso:
    python comparar_modelos.py <dir_yolo> <pesos_yolo.pt> <dir_modelos_rcnn> <salida.json>
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
from PIL import Image
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor
from ultralytics import YOLO

CLASES = ["fondo", "vaca", "otro_animal"]       # etiquetas de torchvision; YOLO usa 0 y 1 -> se suma 1


# ----------------------------------------------------------------------------- datos
def leer_conjunto(dir_yolo, particion):
    """Imágenes y cajas reales (x1, y1, x2, y2 en píxeles, etiquetas 1 y 2) desde las etiquetas YOLO."""
    dir_img = pathlib.Path(dir_yolo) / "images" / particion
    dir_lbl = pathlib.Path(dir_yolo) / "labels" / particion
    datos = []
    for ruta in sorted(dir_img.iterdir()):
        img = Image.open(ruta).convert("RGB")
        W, H = img.size
        cajas, etiquetas = [], []
        for linea in (dir_lbl / (ruta.stem + ".txt")).read_text().split("\n"):
            if not linea.strip():
                continue
            c, xc, yc, w, h = map(float, linea.split())
            cajas.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
            etiquetas.append(int(c) + 1)
        datos.append({"nombre": ruta.name, "ruta": str(ruta), "img": img,
                      "boxes": torch.tensor(cajas, dtype=torch.float32).reshape(-1, 4),
                      "labels": torch.tensor(etiquetas, dtype=torch.int64)})
    return datos


# ----------------------------------------------------------------------------- modelos
def crear_rcnn(tipo, ruta_pesos):
    if tipo == "faster":
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
    else:
        m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 3)
    m.load_state_dict(torch.load(ruta_pesos, map_location="cpu", weights_only=True))
    return m.eval()


class Envoltura:
    """Interfaz común: predecir(PIL) -> dict con boxes, scores, labels (CPU)."""

    def __init__(self, nombre, modelo, es_yolo, ruta_pesos):
        self.nombre, self.modelo, self.es_yolo = nombre, modelo, es_yolo
        self.mb = os.path.getsize(ruta_pesos) / 1e6
        red = modelo.model if es_yolo else modelo
        self.parametros = sum(p.numel() for p in red.parameters())
        self.dispositivo = "cpu"

    def a(self, dispositivo):
        self.dispositivo = dispositivo
        if not self.es_yolo:
            self.modelo.to(dispositivo)
        return self

    @torch.no_grad()
    def predecir(self, img, conf_min=0.001):
        if self.es_yolo:
            r = self.modelo.predict(img, conf=conf_min, imgsz=640, device=self.dispositivo, verbose=False)[0]
            return {"boxes": r.boxes.xyxy.cpu(), "scores": r.boxes.conf.cpu(),
                    "labels": r.boxes.cls.cpu().long() + 1}
        x = pil_to_tensor(img).float().div(255).to(self.dispositivo)
        s = self.modelo([x])[0]
        return {"boxes": s["boxes"].cpu(), "scores": s["scores"].cpu(), "labels": s["labels"].cpu()}


# ----------------------------------------------------------------------------- métricas
def contar_aciertos(pred, real, umbral_score=0.5, umbral_iou=0.5):
    """Misma regla que el laboratorio 2: emparejamiento voraz por confianza, misma clase, IoU >= 0.5."""
    k = pred["scores"] >= umbral_score
    cajas_p, clases_p = pred["boxes"][k], pred["labels"][k]
    cajas_r, clases_r = real["boxes"], real["labels"]
    emparejado = torch.zeros(len(cajas_r), dtype=torch.bool)
    aciertos = 0
    if len(cajas_p) and len(cajas_r):
        ious = box_iou(cajas_p, cajas_r)
        for i in range(len(cajas_p)):
            iou_i = ious[i].clone()
            iou_i[(clases_r != clases_p[i]) | emparejado] = -1
            j = int(iou_i.argmax())
            if iou_i[j] >= umbral_iou:
                emparejado[j] = True
                aciertos += 1
    return aciertos, len(cajas_p) - aciertos, len(cajas_r) - aciertos


def evaluar(env, datos):
    metrica = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    tot = np.zeros(4, dtype=int)            # reales, aciertos, falsos positivos, no detectados
    por_clase_conteo = {c: np.zeros(4, dtype=int) for c in (1, 2)}
    por_imagen = []
    for d in datos:
        p = env.predecir(d["img"])
        metrica.update([p], [{"boxes": d["boxes"], "labels": d["labels"]}])
        a, fp, fn = contar_aciertos(p, d)
        tot += [len(d["labels"]), a, fp, fn]
        for c in (1, 2):                    # misma regla, solo con los objetos y predicciones de la clase c
            kp, kr = p["labels"] == c, d["labels"] == c
            ac, fpc, fnc = contar_aciertos({k: v[kp] for k, v in p.items()},
                                           {"boxes": d["boxes"][kr], "labels": d["labels"][kr]})
            por_clase_conteo[c] += [int(kr.sum()), ac, fpc, fnc]
        por_imagen.append({"imagen": d["nombre"], "reales": len(d["labels"]), "aciertos": a, "fp": fp, "fn": fn})
    r = metrica.compute()
    por_clase = {}
    if r["classes"].numel():                # torchmetrics da el AP por clase promediado en IoU 0.5:0.95
        for c, ap in zip(r["classes"].tolist(), r["map_per_class"].tolist()):
            por_clase[CLASES[int(c)]] = round(float(ap), 3)
    conteo_clase = {CLASES[c]: {"reales": int(v[0]), "aciertos": int(v[1]), "fp": int(v[2]),
                                "no_detectados": int(v[3])} for c, v in por_clase_conteo.items()}
    return {"map50": round(float(r["map_50"]), 3), "map75": round(float(r["map_75"]), 3),
            "map": round(float(r["map"]), 3), "ap_5095_por_clase": por_clase, "conteo_por_clase": conteo_clase,
            "reales": int(tot[0]), "aciertos": int(tot[1]), "fp": int(tot[2]), "no_detectados": int(tot[3]),
            "pct_detectados": round(100 * tot[1] / max(tot[0], 1), 1),
            "precision": round(100 * tot[1] / max(tot[1] + tot[2], 1), 1), "por_imagen": por_imagen}


def medir_tiempo(env, datos, repeticiones=1):
    for d in datos[:2]:
        env.predecir(d["img"], conf_min=0.5)                   # calentamiento
    if env.dispositivo == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 0
    for _ in range(repeticiones):
        for d in datos:
            env.predecir(d["img"], conf_min=0.5)
            n += 1
    if env.dispositivo == "cuda":
        torch.cuda.synchronize()
    return round(1000 * (time.perf_counter() - t0) / n, 1)


def main(dir_yolo, pesos_yolo, dir_rcnn, salida):
    torch.manual_seed(0)
    conjuntos = {"prueba": leer_conjunto(dir_yolo, "test"), "escena_nueva": leer_conjunto(dir_yolo, "escena_nueva")}
    modelos = [
        Envoltura("YOLO11n", YOLO(pesos_yolo), True, pesos_yolo),
        Envoltura("Faster R-CNN", crear_rcnn("faster", f"{dir_rcnn}/faster.pth"), False, f"{dir_rcnn}/faster.pth"),
        Envoltura("Mask R-CNN", crear_rcnn("mask", f"{dir_rcnn}/mask.pth"), False, f"{dir_rcnn}/mask.pth"),
    ]
    resultados = {}
    hay_gpu = torch.cuda.is_available()
    for env in modelos:
        env.a("cuda" if hay_gpu else "cpu")
        res = {"parametros_M": round(env.parametros / 1e6, 2), "pesos_MB": round(env.mb, 1)}
        for nombre, datos in conjuntos.items():
            res[nombre] = evaluar(env, datos)
        res["ms_gpu"] = medir_tiempo(env, conjuntos["prueba"]) if hay_gpu else None
        env.a("cpu")
        torch.set_num_threads(4)
        res["ms_cpu_4hilos"] = medir_tiempo(env, conjuntos["prueba"][:10])
        resultados[env.nombre] = res
        print(f"{env.nombre:>13} | prueba mAP@0.5 {res['prueba']['map50']:.3f} "
              f"({res['prueba']['aciertos']}/{res['prueba']['reales']}, FP {res['prueba']['fp']}) | "
              f"escena nueva mAP@0.5 {res['escena_nueva']['map50']:.3f} "
              f"({res['escena_nueva']['aciertos']}/{res['escena_nueva']['reales']}, FP {res['escena_nueva']['fp']}) | "
              f"GPU {res['ms_gpu']} ms | CPU {res['ms_cpu_4hilos']} ms | {res['pesos_MB']} MB")
    pathlib.Path(salida).write_text(json.dumps(resultados, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Guardado:", salida)


if __name__ == "__main__":
    main(*sys.argv[1:5])
