"""Dibuja el diagrama del pipeline del cerco virtual (figuras/pipeline_cerco_virtual.png).

Uso:
    python dibujar_pipeline.py <salida.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

VERDE = ("#E3F1E7", "#2F7D4A", "#14422A")      # relleno, borde, texto
VIOLETA = ("#ECEBFA", "#4B45A1", "#2B2770")
ARENA = ("#F3EFE3", "#8A7A55", "#4A3F28")
NARANJA = ("#FCE9DF", "#C2410C", "#7A2906")
GRIS = "#6B6B6B"

W, H = 24, 17.5
fig = plt.figure(figsize=(W, H), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
fig.patch.set_facecolor("#FBFBF8")


def caja(x, y, w, h, colores, titulo, lineas, grosor=2.5):
    relleno, borde, texto = colores
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=relleno, ec=borde, lw=grosor))
    ax.text(x + 0.35, y + h - 0.42, titulo, fontsize=25, fontweight="bold", color=texto, va="top")
    ax.text(x + 0.35, y + h - 1.12, "\n".join(lineas), fontsize=18.5, color=texto, va="top", linespacing=1.35)


def flecha(x1, y1, x2, y2, texto="", lado="der", discontinua=False, color=GRIS):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.6, mutation_scale=26,
                                linestyle=(0, (5, 4)) if discontinua else "-"))
    if texto:
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        if lado == "der":
            ax.text(xm + 0.25, ym, texto, fontsize=17, color=GRIS, va="center", style="italic")
        else:
            ax.text(xm, ym + 0.25, texto, fontsize=17, color=GRIS, ha="center", va="bottom", style="italic",
                    bbox=dict(fc="#FBFBF8", ec="none", pad=3))


# Títulos de columna
ax.text(0.8, 16.9, "Inferencia en el corral", fontsize=31, fontweight="bold", color="#15241C", va="top")
ax.text(0.8, 16.15, "Raspberry Pi junto a la cámara fija, cuadro a cuadro", fontsize=19, color=GRIS, va="top")
ax.text(14.2, 16.9, "Entrenamiento (offline, una vez)", fontsize=31, fontweight="bold", color="#15241C", va="top")
ax.text(14.2, 16.15, "GPU: RTX 4060 local o T4 en Colab", fontsize=19, color=GRIS, va="top")

# Columna de inferencia
xi, wi, hi, paso = 0.8, 10.4, 1.85, 2.42
ys = [13.3 - k * paso for k in range(6)]
bloques = [
    (VERDE, "01  Datos", ["Frame RGB del video de la cámara fija (vista cenital)"]),
    (VERDE, "02  Preproceso", ["Redimensiona a 640 px y normaliza (interno de YOLO)"]),
    (VIOLETA, "03  Detector YOLO11n", ["Cajas [x1, y1, x2, y2], clase (vaca / otro_animal)", "y confianza, con los pesos propios"]),
    (VERDE, "04  Posproceso", ["Solo la clase vaca con confianza ≥ 0,5", "Punto de apoyo: centro inferior de la caja (patas)"]),
    (NARANJA, "05  Regla de zona y alerta", ["pointPolygonTest: ¿el punto cae dentro del polígono?", "Alerta si una vaca lleva 5 cuadros seguidos fuera"]),
    (VERDE, "06  Integración", ["Video anotado + JSON cada segundo", "{vacas, dentro, fuera, alerta} → MQTT → aplicativo"]),
]
for y, (col, tit, lin) in zip(ys, bloques):
    caja(xi, y, wi, hi, col, tit, lin)
etiquetas = ["frame RGB", "tensor 640×640", "detecciones", "punto (x, y) por vaca", "estado + alerta"]
for k, et in enumerate(etiquetas):
    flecha(xi + wi / 2, ys[k], xi + wi / 2, ys[k + 1] + hi, et)

# Columna de entrenamiento
xt, wt, ht = 14.2, 9.0, 1.85
yt = [13.3, 13.3 - paso, 13.3 - 2 * paso, 13.3 - 3 * paso]
entren = [
    ("Dataset propio", ["182 imágenes, 406 objetos (vaca / otro_animal)", "Polígonos anotados en makesense"]),
    ("Preparación", ["COCO → YOLO (cajas desde los polígonos)", "128 / 27 / 27, semilla 42 + escena nueva (10)"]),
    ("Ajuste fino y evaluación", ["YOLO11n preentrenado en COCO, 60 épocas", "Comparado con Faster R-CNN y Mask R-CNN"]),
    ("Modelo entrenado", ["yolo11n_cerco_best.pt (5,5 MB)", "mAP@0.5 prueba 0,926 · vaca 19/20 en escena nueva"]),
]
for y, (tit, lin) in zip(yt, entren):
    caja(xt, y, wt, ht, VIOLETA, tit, lin)
for k in range(3):
    flecha(xt + wt / 2, yt[k], xt + wt / 2, yt[k + 1] + ht)

# Zona permitida
yz = ys[4]
caja(xt, yz, wt, ht, ARENA, "Zona permitida", ["Polígono configurable, puntos normalizados", "Se dibuja una vez sobre la imagen de la cámara"])

# Conexiones entre columnas
flecha(xt, yt[3] + ht / 2, xi + wi, ys[2] + ht / 2, discontinua=True, color="#4B45A1")
ax.text(12.7, ys[2] + 0.2, "carga de pesos", fontsize=17, color=GRIS, ha="center", style="italic",
        bbox=dict(fc="#FBFBF8", ec="none", pad=3))
flecha(xt, yz + ht / 2, xi + wi, yz + ht / 2, "polígono", lado="arriba", color="#8A7A55")

fig.savefig(sys.argv[1], dpi=100, facecolor=fig.get_facecolor())
print("Listo:", sys.argv[1])
