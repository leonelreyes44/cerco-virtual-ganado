"""Arma el dataset v2: el dataset YOLO original + imágenes sintéticas revisadas, solo en entrenamiento.

1. Aplica las correcciones de la revisión manual a las cajas de LocateAnything (CORRECCIONES).
2. Guarda las sintéticas como JPG (lado mayor 1600 px) con etiquetas YOLO en <dir_sinteticas>.
3. Separa con semilla 42 un 20 % de las sintéticas como `prueba_sintetica` (no se entrena con ellas).
4. Copia <datos_yolo> a <datos_yolo_v2> y agrega el resto de sintéticas a `train`.
   `val`, `test` y `escena_nueva` quedan idénticas (reales): la comparación v1/v2 es justa.

Uso:
    python armar_dataset_v2.py <dir_imagenes_generadas> <cajas.json> <dir_sinteticas> <datos_yolo> <datos_yolo_v2>
    python armar_dataset_v2.py --solo-copiar <dir_sinteticas> <datos_yolo> <datos_yolo_v2>
        (solo el paso 4, con las sintéticas ya revisadas de datos_sinteticos.zip)
"""
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

LADO_MAX = 1600
# Revisión manual de las 65 cajas propuestas (2026-11-30). Índices = orden de la lista de objetos.
EXCLUIR = {
    "Gemini_Generated_Image_daww6idaww6idaww (4).png",   # una sola caja para dos vacas
    "Gemini_Generated_Image_htucnyhtucnyhtuc (7).png",   # vacas echadas como perro y cabra, cajas cortadas
    "farm_34.jpg",                                       # una caja para dos vacas; faltan 5 animales
}
CORRECCIONES = {
    "Gemini_Generated_Image_htucnyhtucnyhtuc (9).png": {"clase": {7: "vaca", 8: "vaca"}},  # Holstein echadas
    "farm_32.jpg": {"clase": {0: "otro_animal"}},          # oveja marcada como vaca
    "farm_33.jpg": {"clase": {2: "vaca"}},                 # Holstein marcada como cabra
    "farm_43.jpg": {"clase": {8: "vaca"}},
    "farm_44.jpg": {"clase": {3: "vaca", 4: "vaca"}},      # Holstein marcadas como cerdo
    "farm_55.jpg": {"clase": {2: "vaca"}, "borrar": [8]},  # Holstein como perro; caja suelta
    "farm_60.jpg": {"clase": {0: "otro_animal"}},          # cerdo marcado como vaca
    # cajas que faltaban (coordenadas normalizadas x1, y1, x2, y2)
    "farm_48.jpg": {"agregar": [("vaca", (0.233, 0.689, 0.409, 0.849))]},
    "farm_53.jpg": {"agregar": [("otro_animal", (0.517, 0.193, 0.678, 0.348))]},
}
CLASES = ["vaca", "otro_animal"]


def objetos_corregidos(nombre, d):
    c = CORRECCIONES.get(nombre, {})
    W, H = d["ancho"], d["alto"]
    objs = []
    for k, o in enumerate(d["objetos"]):
        if k in c.get("borrar", []):
            continue
        objs.append((c.get("clase", {}).get(k, o["clase"]), [o["caja"][0] / W, o["caja"][1] / H,
                                                             o["caja"][2] / W, o["caja"][3] / H]))
    for clase, caja in c.get("agregar", []):
        objs.append((clase, list(caja)))
    return objs


def linea_yolo(clase, caja):
    x1, y1, x2, y2 = [min(1.0, max(0.0, v)) for v in caja]
    return f"{CLASES.index(clase)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def main(dir_img, cajas_json, dir_sint, datos_yolo, datos_v2):
    dir_img, dir_sint, datos_yolo, datos_v2 = map(Path, (dir_img, dir_sint, datos_yolo, datos_v2))
    cajas = json.load(open(cajas_json, encoding="utf-8"))
    (dir_sint / "images").mkdir(parents=True, exist_ok=True)
    (dir_sint / "labels").mkdir(parents=True, exist_ok=True)
    nombres, conteo = [], {c: 0 for c in CLASES}
    for i, nombre in enumerate(sorted(cajas)):
        if nombre in EXCLUIR:
            continue
        destino = f"sint_{i:02d}"
        img = Image.open(dir_img / nombre).convert("RGB")
        esc = min(1.0, LADO_MAX / max(img.size))
        if esc < 1:
            img = img.resize((round(img.width * esc), round(img.height * esc)), Image.LANCZOS)
        img.save(dir_sint / "images" / f"{destino}.jpg", quality=92)
        objs = objetos_corregidos(nombre, cajas[nombre])
        for clase, _ in objs:
            conteo[clase] += 1
        (dir_sint / "labels" / f"{destino}.txt").write_text("\n".join(linea_yolo(*o) for o in objs) + "\n",
                                                           encoding="utf-8")
        nombres.append((destino, nombre))
    random.Random(42).shuffle(nombres)
    n_prueba = round(0.2 * len(nombres))
    particion = {"prueba_sintetica": sorted(nombres[:n_prueba]), "train": sorted(nombres[n_prueba:])}
    (dir_sint / "particion.json").write_text(json.dumps(particion, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Sintéticas: {len(nombres)} imágenes ({len(particion['train'])} entrenamiento, {n_prueba} prueba) | "
          + " | ".join(f"{c}: {n}" for c, n in conteo.items()))
    copiar(dir_sint, datos_yolo, datos_v2)


def copiar(dir_sint, datos_yolo, datos_v2):
    """Paso 4: arma datos_yolo_v2 a partir de las sintéticas ya revisadas (images/, labels/, particion.json)."""
    dir_sint, datos_yolo, datos_v2 = map(Path, (dir_sint, datos_yolo, datos_v2))
    particion = json.load(open(dir_sint / "particion.json", encoding="utf-8"))
    if datos_v2.exists():
        shutil.rmtree(datos_v2)
    shutil.copytree(datos_yolo, datos_v2)
    for part, destino_part in (("train", "train"), ("prueba_sintetica", "prueba_sintetica")):
        (datos_v2 / "images" / destino_part).mkdir(parents=True, exist_ok=True)
        (datos_v2 / "labels" / destino_part).mkdir(parents=True, exist_ok=True)
        for destino, _ in particion[part]:
            shutil.copyfile(dir_sint / "images" / f"{destino}.jpg", datos_v2 / "images" / destino_part / f"{destino}.jpg")
            shutil.copyfile(dir_sint / "labels" / f"{destino}.txt", datos_v2 / "labels" / destino_part / f"{destino}.txt")
    yaml = (f"path: {datos_v2.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n  0: vaca\n  1: otro_animal\n")
    (datos_v2 / "datos.yaml").write_text(yaml, encoding="utf-8")
    print("Listo:", datos_v2 / "datos.yaml", "| train:", len(list((datos_v2 / "images" / "train").iterdir())))


if __name__ == "__main__":
    if sys.argv[1] == "--solo-copiar":
        copiar(*sys.argv[2:5])
    else:
        main(*sys.argv[1:6])
