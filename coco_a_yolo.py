"""Convierte el dataset propio (COCO con polígonos) al formato de YOLO para detección.

Usa exactamente la misma partición que el laboratorio 2 (función dividir():
torch.randperm con semilla 42, 15 % prueba y 15 % validación, en el orden de
las imágenes anotadas del JSON), para comparar YOLO con Faster R-CNN y
Mask R-CNN sobre las mismas 27 imágenes de prueba.

Uso:
    python coco_a_yolo.py <dir_dataset> <dir_validacion_externa> <dir_salida>
"""
import json
import pathlib
import shutil
import sys

import torch

CLASES = ["vaca", "otro_animal"]          # id YOLO 0 y 1 (en COCO: 1 y 2)


def cargar(archivo_json):
    coco = json.loads(pathlib.Path(archivo_json).read_text(encoding="utf-8"))
    nombre_cat = {c["id"]: c["name"] for c in coco["categories"]}
    anots = {}
    for a in coco["annotations"]:
        anots.setdefault(a["image_id"], []).append(a)
    imagenes = [im for im in coco["images"] if im["id"] in anots]   # igual que DatasetPropio
    return imagenes, anots, nombre_cat


def caja_de(a):
    """Caja (x1, y1, x2, y2) a partir de los polígonos; si no hay, el bbox COCO."""
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg:
        xs = [p for poli in seg for p in poli[0::2]]
        ys = [p for poli in seg for p in poli[1::2]]
        if xs and ys:
            return min(xs), min(ys), max(xs), max(ys)
    x, y, w, h = a["bbox"]
    return x, y, x + w, y + h


def escribir(imagenes, anots, nombre_cat, dir_imgs, salida, particion):
    (salida / "images" / particion).mkdir(parents=True, exist_ok=True)
    (salida / "labels" / particion).mkdir(parents=True, exist_ok=True)
    n_obj = {c: 0 for c in CLASES}
    for im in imagenes:
        shutil.copyfile(dir_imgs / im["file_name"], salida / "images" / particion / im["file_name"])
        W, H = im["width"], im["height"]
        lineas = []
        for a in anots[im["id"]]:
            clase = nombre_cat[a["category_id"]]
            x1, y1, x2, y2 = caja_de(a)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            lineas.append(f"{CLASES.index(clase)} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                          f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            n_obj[clase] += 1
        nombre_txt = pathlib.Path(im["file_name"]).with_suffix(".txt").name
        (salida / "labels" / particion / nombre_txt).write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"{particion:>10}: {len(imagenes):3d} imágenes | " +
          " | ".join(f"{c}: {n}" for c, n in n_obj.items()))
    return [im["file_name"] for im in imagenes]


def main(dir_dataset, dir_validacion, dir_salida):
    dir_dataset, dir_validacion = pathlib.Path(dir_dataset), pathlib.Path(dir_validacion)
    salida = pathlib.Path(dir_salida)
    if salida.exists():
        shutil.rmtree(salida)

    imagenes, anots, nombre_cat = cargar(dir_dataset / "anotaciones.json")
    n = len(imagenes)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
    n_test, n_val = round(n * 0.15), round(n * 0.15)
    particiones = {
        "test": [imagenes[i] for i in perm[:n_test]],
        "val": [imagenes[i] for i in perm[n_test:n_test + n_val]],
        "train": [imagenes[i] for i in perm[n_test + n_val:]],
    }
    lista = {}
    for nombre, ims in particiones.items():
        lista[nombre] = escribir(ims, anots, nombre_cat, dir_dataset, salida, nombre)

    # Validación externa: escena nueva del laboratorio 2 (10 imágenes, 44 objetos)
    ims_ext, anots_ext, cat_ext = cargar(dir_validacion / "anotaciones.json")
    lista["escena_nueva"] = escribir(ims_ext, anots_ext, cat_ext, dir_validacion, salida, "escena_nueva")

    (salida / "particiones.json").write_text(json.dumps(lista, indent=1, ensure_ascii=False), encoding="utf-8")
    yaml = (f"path: {salida.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"names:\n  0: vaca\n  1: otro_animal\n")
    (salida / "datos.yaml").write_text(yaml, encoding="utf-8")
    print("Listo:", salida / "datos.yaml")


if __name__ == "__main__":
    main(*sys.argv[1:4])
