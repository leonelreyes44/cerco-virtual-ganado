"""Preanotación con cajas de las imágenes sintéticas (generadas con IA) usando LocateAnything-3B.

Reutiliza las funciones de `lab2_parte_b_dataset/preanotar.py` (mismo modelo y misma revisión fijada).
Solo cajas: YOLO no necesita máscaras. Clases: `vaca` = solo Holstein (cow); todo lo demás = `otro_animal`.
Las cajas son una propuesta: se revisan y corrigen una por una antes de entrenar.

Uso:
    python anotar_sinteticas.py <dir_imagenes> <cajas.json> [limite]
"""
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab2_parte_b_dataset"))
import preanotar as pa  # noqa: E402

pa.CATEGORIAS_LA = ["cow", "horse", "dog", "chicken", "pig", "sheep", "goat"]
LADO_MAX = 1280  # las imágenes generadas miden ~2300 px; se reducen para el modelo y las cajas se reescalan


def main(dir_img, salida, limite=None):
    archivos = sorted(p for p in Path(dir_img).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:limite]
    hechos = json.load(open(salida, encoding="utf-8")) if Path(salida).exists() else {}
    pendientes = [p for p in archivos if p.name not in hechos]
    print(f"{len(hechos)} ya anotadas; faltan {len(pendientes)}", flush=True)
    if not pendientes:
        return
    tok, proc, model = pa.cargar_locateanything()
    for k, p in enumerate(pendientes, 1):
        img = Image.open(p).convert("RGB")
        esc = min(1.0, LADO_MAX / max(img.size))
        peq = img.resize((round(img.width * esc), round(img.height * esc))) if esc < 1 else img
        resp = pa.detectar(tok, proc, model, peq, pa.CATEGORIAS_LA)
        objetos = []
        for etq, caja in pa.interpretar(resp, peq.width, peq.height):
            clase = "vaca" if etq == "cow" else "otro_animal"
            objetos.append({"clase": clase, "etiqueta_modelo": etq, "caja": [round(v / esc, 1) for v in caja]})
        hechos[p.name] = {"ancho": img.width, "alto": img.height, "respuesta": resp, "objetos": objetos}
        print(f"[{k}/{len(pendientes)}] {p.name}: {[o['etiqueta_modelo'] for o in objetos]}", flush=True)
        json.dump(hechos, open(salida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Cajas guardadas en", salida)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
