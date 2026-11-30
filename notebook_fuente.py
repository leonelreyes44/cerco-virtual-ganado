# %% [markdown]
# # Cerco virtual para ganado con visión computacional
#
# **Proyecto final — Visión Computacional con Deep Learning** · Especialización en Inteligencia Artificial, Universidad Autónoma de Occidente · Profesor: Nicolas Llanos Neuta · 2026-2
#
# **Equipo:** Leonel Mauricio Reyes Rodríguez · Karolain Duque
#
# **Repositorio:** https://github.com/leonelreyes44/cerco-virtual-ganado
#
# ## Resumen
#
# Proponemos un **cerco virtual**: una cámara fija observa el corral, un detector de objetos ubica cada vaca y una regla geométrica decide si sus patas están dentro o fuera de una zona permitida dibujada sobre la imagen. Si una vaca permanece fuera, el sistema emite una alerta y publica telemetría (conteo, vacas dentro y fuera) para un aplicativo remoto.
#
# Construimos un dataset propio de **182 imágenes y 406 objetos** (`vaca` y `otro_animal`) con figuras a escala fotografiadas desde arriba, anotado con polígonos. Comparamos tres detectores preentrenados y ajustados con esos datos (**YOLO11n**, **Faster R-CNN** y **Mask R-CNN**) sobre la misma partición y sobre una escena nueva. Elegimos **YOLO11n**: en la clase vaca iguala o supera a los R-CNN, con menos falsas alarmas, y es unas **50 veces más rápido en CPU** y unas 30 veces más liviano, lo que lo hace viable en un sistema embebido como la Raspberry Pi. El notebook termina con el sistema completo funcionando sobre un video: detección, regla de zona, alerta y telemetría.
#
# ## Cómo ejecutar este notebook
#
# 1. En Colab: *Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)*.
# 2. *Ejecutar todas*. La primera celda instala Ultralytics y descarga del *release* del repositorio el paquete `datos_lab_deteccion.zip` (unos 330 MB): `dataset/` (imágenes y `anotaciones.json`), `validacion/` (escena nueva), `modelos/` (`faster.pth` y `mask.pth` del laboratorio 2) y el video `mi_video.mp4`. Los pesos de los R-CNN superan el límite de 100 MB por archivo de GitHub, por eso no están en el código.
# 3. El entrenamiento de YOLO tarda unos 6 a 8 minutos en una T4.
#
# Fuera de Colab, descomprime el paquete en una carpeta `lab_deteccion/` junto al notebook, o ajusta `BASE`.

# %%
import os, sys, json, time, shutil, pathlib, random
os.environ["YOLO_VERBOSE"] = "False"                  # registro corto de Ultralytics

URL_DATOS = ("https://github.com/leonelreyes44/cerco-virtual-ganado/releases/download/"
             "v1.0/datos_lab_deteccion.zip")
EN_COLAB = "google.colab" in sys.modules
if EN_COLAB:
    !pip install -q ultralytics torchmetrics pycocotools
    TRABAJO = "/content/proyecto_cerco"                 # carpeta local de trabajo
    BASE = f"{TRABAJO}/lab_deteccion"                   # datos y pesos del laboratorio 2
else:
    TRABAJO = os.getcwd()
    BASE = next((r for r in [f"{TRABAJO}/lab_deteccion", "G:/Mi unidad/lab_deteccion"]
                 if os.path.isdir(r)), f"{TRABAJO}/lab_deteccion")

if not os.path.isfile(f"{BASE}/dataset/anotaciones.json"):  # primera ejecución: bajar el paquete
    import urllib.request, zipfile
    os.makedirs(BASE, exist_ok=True)
    print("Descargando", URL_DATOS)
    urllib.request.urlretrieve(URL_DATOS, f"{TRABAJO}/datos.zip")
    with zipfile.ZipFile(f"{TRABAJO}/datos.zip") as z:
        z.extractall(BASE)
    os.remove(f"{TRABAJO}/datos.zip")
print("Datos en:", BASE)

DIR_DATASET, DIR_ESCENA = f"{BASE}/dataset", f"{BASE}/validacion"
DIR_MODELOS_RCNN, VIDEO = f"{BASE}/modelos", f"{BASE}/mi_video.mp4"
DIR_YOLO = f"{TRABAJO}/datos_yolo"
DIR_RESULTADOS = f"{TRABAJO}/resultados"
os.makedirs(DIR_RESULTADOS, exist_ok=True)

import numpy as np, pandas as pd, cv2, torch, torchvision
import matplotlib.pyplot as plt
from PIL import Image

def fijar_semilla(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
fijar_semilla(42)

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
print("PyTorch", torch.__version__, "| torchvision", torchvision.__version__, "| dispositivo:", DISPOSITIVO,
      f"({torch.cuda.get_device_name(0)})" if DISPOSITIVO == "cuda" else "")

# %% [markdown]
# # 1. Introducción: definición y justificación del problema
#
# **Situación.** En Colombia muchos potreros son extensos y el ganado se revisa a simple vista, con recorridos. Eso deja espacio para fugas, pérdidas y abigeato: Fedegán reportó más de 26.000 casos de hurto de ganado entre 2010 y 2019, y el **Valle del Cauca** registró 1.438 casos en ese periodo (séptimo departamento del país).
#
# **Problema.** ¿Cómo saber de forma automática si las vacas están dentro de la zona permitida, sin vigilar el potrero y **sin ponerle un dispositivo a cada animal**? Las cercas virtuales comerciales (Halter, Nofence, eShepherd) usan un collar con GPS por animal; los trabajos de visión en Colombia que encontramos usan drones para contar ganado. No encontramos un cerco virtual con **cámara fija y zona permitida**, y en el Valle del Cauca no encontramos proyectos de visión para ganado: ahí está la brecha.
#
# **Usuario e impacto.** El mayordomo recibe una alerta sin recorrer el predio y el administrador tiene un registro del conteo en el tiempo.
#
# **¿Por qué visión computacional?** Lo que importa es visual: *qué* hay en el potrero y *dónde* está en la imagen. Un detector de objetos entrega la posición de cada animal, y con ella se decide si está dentro de la zona; además distingue la vaca de otros animales para no dar falsas alarmas. Una sola cámara vigila todo el hato a la vez.
#
# **Objetivo.** Construir un pipeline de extremo a extremo que, a partir del video de una cámara fija, detecte las vacas, cuente cuántas hay dentro y fuera de una zona permitida, dispare una alerta cuando una vaca sale y produzca la telemetría que consumiría un aplicativo web.
#
# **Alcance (producto mínimo viable).** Detección de `vaca` frente a `otro_animal` en una maqueta con figuras a escala y cámara cenital. En el avance 1 planteamos también personas y vehículos; los dejamos fuera del MVP para concentrar los datos en la distinción que más pesa en la alerta (vaca frente a otros animales). Fuera de alcance: seguimiento de cada animal en el tiempo, despliegue físico en campo e interfaz gráfica.

# %% [markdown]
# # 2. Metodología: pipeline del sistema
#
# ![pipeline](attachment:pipeline.png)
#
# El sistema tiene dos partes:
#
# * **Entrenamiento (offline, una vez, con GPU):** dataset propio → preparación y partición → ajuste fino y evaluación del detector → archivo de pesos de 5,5 MB, que se copia una vez al dispositivo. La zona permitida es un polígono que se dibuja una vez sobre la imagen de la cámara.
# * **Inferencia en el borde (Raspberry Pi con cámara fija), cuadro a cuadro:**
#
# | Bloque | Qué hace | En este notebook |
# |---|---|---|
# | 01 Datos | Frame RGB de la cámara fija | Video `mi_video.mp4` de la maqueta |
# | 02 Preproceso | Redimensionar a 640 y normalizar (lo hace YOLO internamente) | `model.predict(imgsz=640)` |
# | 03 Detector | YOLO11n con pesos propios → clase, caja `[x1, y1, x2, y2]` y confianza | Secciones 6 y 8 |
# | 04 Posproceso | Umbral de confianza 0,5, filtro de clase (solo `vaca`) y punto de apoyo: el centro inferior de la caja (las patas) | Sección 8 |
# | 05 Regla de zona y alerta | `cv2.pointPolygonTest` decide si el punto está dentro del polígono; alerta si una vaca lleva 5 cuadros seguidos fuera | Sección 8 |
# | 06 Integración | Video anotado y telemetría JSON por segundo (conteo, dentro, fuera, alerta) hacia un broker MQTT y un aplicativo web | Simulada en `telemetria.jsonl` |
#
# Las seis fases del proyecto siguen este orden: recolección (sección 3), preparación (4), selección de modelos (5), implementación y entrenamiento (6), evaluación (7) e interpretación y aplicación (8).

# %% [markdown]
# # 3. Fase 1 — Recolección de datos
#
# * **Origen:** datos **propios**. Figuras de juguete (vacas Holstein y otros animales: caballo, perro, gallina, cerdo, oveja) fotografiadas y grabadas con celular. La mayoría de las tomas son **desde arriba**, en un corral de maqueta, como la cámara fija del sistema; algunas fotos tienen otros ángulos y fondos para dar variedad.
# * **Captura:** dos sesiones (2026-11-19/20 y 2026-11-22) con celular: fotos y videos cortos; de los videos se extrajeron cuadros variados (se descartaron borrosos, duplicados y cuadros con la mano).
# * **Cantidad final:** 182 imágenes anotadas, 406 objetos. Además, una **escena nueva** reservada (10 cuadros de otro video, 44 objetos) que no se usa ni para entrenar ni para elegir hiperparámetros.
# * **Pertinencia:** la vista desde arriba, el corral y la mezcla de animales reproducen la situación del cerco; la clase `otro_animal` hace de distractor.

# %%
anot = json.loads(pathlib.Path(f"{DIR_DATASET}/anotaciones.json").read_text(encoding="utf-8"))
print(f"{len(anot['images'])} imágenes | {len(anot['annotations'])} objetos | categorías:",
      [c["name"] for c in anot["categories"]])

ejemplos = ["foto_f00.jpg"] + [im["file_name"] for im in anot["images"][::23]][:5]
fig, ejes = plt.subplots(2, 3, figsize=(15, 7))
for eje, nombre in zip(ejes.ravel(), ejemplos):
    eje.imshow(Image.open(f"{DIR_DATASET}/{nombre}")); eje.set_title(nombre, fontsize=9); eje.axis("off")
plt.suptitle("Ejemplos del dataset propio"); plt.tight_layout(); plt.show()

# %% [markdown]
# # 4. Fase 2 — Preparación de los datos
#
# **Anotación semiautomática con revisión humana.** Un modelo de visión y lenguaje (LocateAnything-3B) propuso cajas y clases; **SAM 2.1** las convirtió en máscaras; luego revisamos y corregimos **cada imagen** en makesense.ai (clases mal asignadas, animales del fondo sin anotar, duplicados) y exportamos en **COCO JSON con polígonos**. La escena nueva se revisó aparte.
#
# **Partición.** Reproducimos exactamente la del laboratorio 2 (`torch.randperm` con semilla 42: 70 % / 15 % / 15 %) para que la comparación con los modelos de ese laboratorio sea sobre **las mismas imágenes de prueba**.
#
# **Conversión a YOLO.** YOLO usa un `.txt` por imagen con `clase x_centro y_centro ancho alto` normalizados a [0, 1]. La caja de cada objeto sale de los extremos de su polígono.

# %%
CLASES = ["vaca", "otro_animal"]          # ids YOLO 0 y 1

def cargar_coco(archivo):
    coco = json.loads(pathlib.Path(archivo).read_text(encoding="utf-8"))
    nombre_cat = {c["id"]: c["name"] for c in coco["categories"]}
    anots = {}
    for a in coco["annotations"]:
        anots.setdefault(a["image_id"], []).append(a)
    return [im for im in coco["images"] if im["id"] in anots], anots, nombre_cat

def caja_de(a):
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg:
        xs = [p for poli in seg for p in poli[0::2]]; ys = [p for poli in seg for p in poli[1::2]]
        return min(xs), min(ys), max(xs), max(ys)
    x, y, w, h = a["bbox"]; return x, y, x + w, y + h

def escribir_yolo(imagenes, anots, nombre_cat, dir_imgs, particion):
    (pathlib.Path(DIR_YOLO) / "images" / particion).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(DIR_YOLO) / "labels" / particion).mkdir(parents=True, exist_ok=True)
    conteo = {c: 0 for c in CLASES}
    for im in imagenes:
        shutil.copyfile(f"{dir_imgs}/{im['file_name']}", f"{DIR_YOLO}/images/{particion}/{im['file_name']}")
        W, H, lineas = im["width"], im["height"], []
        for a in anots[im["id"]]:
            clase = nombre_cat[a["category_id"]]
            x1, y1, x2, y2 = caja_de(a)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            lineas.append(f"{CLASES.index(clase)} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            conteo[clase] += 1
        pathlib.Path(f"{DIR_YOLO}/labels/{particion}/{pathlib.Path(im['file_name']).stem}.txt").write_text("\n".join(lineas) + "\n")
    return {"imágenes": len(imagenes), **conteo}

def _quitar_solo_lectura(funcion, ruta, _):
    os.chmod(ruta, 0o700); funcion(ruta)          # archivos de Drive pueden venir de solo lectura (Windows)
if os.path.exists(DIR_YOLO):
    shutil.rmtree(DIR_YOLO, onerror=_quitar_solo_lectura)
imagenes, anots, nombre_cat = cargar_coco(f"{DIR_DATASET}/anotaciones.json")
n = len(imagenes)
perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
n_test = n_val = round(n * 0.15)
particiones = {"train": perm[n_test + n_val:], "val": perm[n_test:n_test + n_val], "test": perm[:n_test]}

resumen = {}
for nombre, idx in particiones.items():
    resumen[nombre] = escribir_yolo([imagenes[i] for i in idx], anots, nombre_cat, DIR_DATASET, nombre)
im_esc, an_esc, cat_esc = cargar_coco(f"{DIR_ESCENA}/anotaciones.json")
resumen["escena_nueva"] = escribir_yolo(im_esc, an_esc, cat_esc, DIR_ESCENA, "escena_nueva")

pathlib.Path(f"{DIR_YOLO}/datos.yaml").write_text(
    f"path: {pathlib.Path(DIR_YOLO).resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
    "names:\n  0: vaca\n  1: otro_animal\n")
tabla_particion = pd.DataFrame(resumen).T
tabla_particion

# %% [markdown]
# **Distribución de clases.** Hay más objetos de `otro_animal` que de `vaca` (unos 2,4 a 1), porque cada escena tiene varios animales y solo dos modelos de vaca. No se generaron copias aumentadas para equilibrar: el *data augmentation* (volteos, mosaico, cambios de color y escala) se aplica **solo durante el entrenamiento**, para no contaminar validación ni prueba.

# %%
def dibujar_etiquetas(particion, nombre, eje):
    img = cv2.cvtColor(cv2.imread(f"{DIR_YOLO}/images/{particion}/{nombre}"), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    for linea in pathlib.Path(f"{DIR_YOLO}/labels/{particion}/{pathlib.Path(nombre).stem}.txt").read_text().split("\n"):
        if linea.strip():
            c, xc, yc, w, h = map(float, linea.split())
            color = (60, 200, 60) if int(c) == 0 else (230, 140, 40)
            cv2.rectangle(img, (int((xc - w/2) * W), int((yc - h/2) * H)), (int((xc + w/2) * W), int((yc + h/2) * H)), color, 3)
    eje.imshow(img); eje.set_title(f"{particion}: {nombre}", fontsize=9); eje.axis("off")

fig, ejes = plt.subplots(1, 3, figsize=(16, 5))
for eje, part in zip(ejes, ["train", "test", "escena_nueva"]):
    dibujar_etiquetas(part, sorted(os.listdir(f"{DIR_YOLO}/images/{part}"))[0], eje)
plt.suptitle("Etiquetas convertidas a YOLO (verde: vaca, naranja: otro_animal)"); plt.tight_layout(); plt.show()

# %% [markdown]
# # 5. Fase 3 — Selección de técnicas y modelos
#
# La tarea de visión es **detección de objetos**: para la regla de zona basta con la caja de cada vaca (su borde inferior marca dónde están las patas) y con contar instancias. Consideramos cuatro alternativas, todas preentrenadas y ajustadas con nuestros datos:
#
# | Alternativa | Tipo | A favor | En contra para el cerco |
# |---|---|---|---|
# | Línea base clásica (laboratorio 1) | SIFT + bolsa de palabras visuales + SVM | Liviana, interpretable | Solo clasifica la imagen completa; 38 a 42 % de exactitud en 4 clases, y vaca frente a otro animal cerca del azar |
# | U-Net (examen final) | Segmentación semántica | Máscara por píxel (mIoU 0,753 con CE + Dice) | **No separa una vaca de otra**: no permite contar ni ubicar cada animal |
# | Faster R-CNN / Mask R-CNN (laboratorio 2) | Detección (y segmentación de instancias) de dos etapas, ResNet-50 + FPN | Muy precisos | Unos 41 a 44 millones de parámetros, 166 a 176 MB; lentos en CPU |
# | **YOLO11n** | Detector de **una etapa** (Ultralytics), preentrenado en COCO | 2,6 millones de parámetros, 5,5 MB, pensado para tiempo real y dispositivos pequeños | Puede perder precisión frente a modelos grandes |
#
# **Criterio de selección.** El sistema debe correr en el borde (Raspberry Pi), donde no hay GPU; el profesor aprobó YOLO "siempre y cuando lo puedan justificar". Por eso comparamos los detectores en **precisión sobre la clase vaca, falsas alarmas y velocidad en CPU**, con los mismos datos. Si YOLO queda cerca en precisión y es mucho más rápido, es la mejor opción para este caso de uso.

# %% [markdown]
# # 6. Fase 4 — Implementación y entrenamiento
#
# Ajuste fino de **YOLO11n** desde los pesos de COCO. Configuración: 60 épocas, imágenes de 640 píxeles, lote de 16, semilla 42, paciencia de 25 épocas sin mejora (*early stopping*) y el *data augmentation* por defecto de Ultralytics (mosaico, volteo horizontal, HSV, escala y traslación). Se guarda el modelo de la mejor época según el mAP de validación.

# %%
from ultralytics import YOLO

inicio = time.time()
modelo_yolo = YOLO("yolo11n.pt")
modelo_yolo.train(data=f"{DIR_YOLO}/datos.yaml", epochs=60, imgsz=640, batch=16, seed=42, deterministic=True,
                  patience=25, project=f"{TRABAJO}/modelos", name="yolo11n_cerco", exist_ok=True,
                  workers=2, plots=True, verbose=False)
print(f"Tiempo de entrenamiento: {time.time() - inicio:.0f} s")
PESOS_YOLO = f"{TRABAJO}/modelos/yolo11n_cerco/weights/best.pt"

# %%
historia = pd.read_csv(f"{TRABAJO}/modelos/yolo11n_cerco/results.csv")
historia.columns = historia.columns.str.strip()
fig, ejes = plt.subplots(1, 2, figsize=(14, 4.5))
for c, nombre in [("train/box_loss", "entrenamiento: caja"), ("train/cls_loss", "entrenamiento: clase"),
                  ("val/box_loss", "validación: caja"), ("val/cls_loss", "validación: clase")]:
    ejes[0].plot(historia["epoch"], historia[c], label=nombre)
ejes[0].set_yscale("log"); ejes[0].set_xlabel("época"); ejes[0].set_title("Pérdidas (escala log)"); ejes[0].legend()
ejes[1].plot(historia["epoch"], historia["metrics/mAP50(B)"], label="mAP@0.5")
ejes[1].plot(historia["epoch"], historia["metrics/mAP50-95(B)"], label="mAP@[.5:.95]")
ejes[1].set_xlabel("época"); ejes[1].set_title("Métricas en validación"); ejes[1].legend()
plt.tight_layout(); plt.show()
mejor = historia.loc[historia["metrics/mAP50-95(B)"].idxmax()]
print(f"Mejor época {int(mejor['epoch'])}: mAP@0.5 {mejor['metrics/mAP50(B)']:.3f} | mAP@[.5:.95] {mejor['metrics/mAP50-95(B)']:.3f}")

# %% [markdown]
# La pérdida de clase en validación oscila mucho en las primeras épocas, mientras la cabeza nueva de 2 clases se adapta, y luego converge con la de entrenamiento. El mAP de validación sube hasta unas 30 a 45 épocas y después oscila; se conserva la época con mejor mAP. Desde la época 30, aproximadamente, la pérdida de entrenamiento sigue bajando mientras la de validación se estanca: es un **sobreajuste leve**, esperable con 128 imágenes de entrenamiento. Por eso se conserva la mejor época según el mAP de validación (y la paciencia de 25 épocas actúa como *early stopping*); el *data augmentation* y el preentrenamiento en COCO evitan que la brecha crezca más.

# %% [markdown]
# # 7. Fase 5 — Evaluación y validación
#
# Evaluamos los tres detectores sobre los mismos dos conjuntos: **prueba** (27 imágenes, 45 objetos) y **escena nueva** (10 imágenes, 44 objetos, otro video que ningún modelo vio). Faster R-CNN y Mask R-CNN se cargan con los pesos entrenados en el laboratorio 2.
#
# Métricas:
# * **mAP@0.5, mAP@0.75 y mAP@[.5:.95]** de cajas (torchmetrics), que resumen la curva precisión-sensibilidad en distintos niveles de exigencia de solapamiento (IoU).
# * **Aciertos, falsos positivos (FP) y no detectados** con confianza ≥ 0,5: una detección acierta si es de la misma clase y tiene IoU ≥ 0,5 con un objeto real (misma regla del laboratorio 2). Es lo que vería el usuario del cerco.
# * **Tiempo por imagen** en GPU y en CPU con 4 hilos (aproximación a un dispositivo sin GPU), y tamaño del modelo.

# %%
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import box_iou
from torchvision.transforms.functional import pil_to_tensor

ETIQUETAS = ["fondo", "vaca", "otro_animal"]       # torchvision: 1 = vaca, 2 = otro_animal

def leer_conjunto(particion):
    datos = []
    for ruta in sorted(pathlib.Path(f"{DIR_YOLO}/images/{particion}").iterdir()):
        img = Image.open(ruta).convert("RGB"); W, H = img.size
        cajas, etiquetas = [], []
        for linea in pathlib.Path(f"{DIR_YOLO}/labels/{particion}/{ruta.stem}.txt").read_text().split("\n"):
            if linea.strip():
                c, xc, yc, w, h = map(float, linea.split())
                cajas.append([(xc - w/2) * W, (yc - h/2) * H, (xc + w/2) * W, (yc + h/2) * H]); etiquetas.append(int(c) + 1)
        datos.append({"nombre": ruta.name, "img": img, "boxes": torch.tensor(cajas).reshape(-1, 4),
                      "labels": torch.tensor(etiquetas, dtype=torch.int64)})
    return datos

def crear_rcnn(tipo):
    if tipo == "faster":
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    else:
        m = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, 3)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
    m.load_state_dict(torch.load(f"{DIR_MODELOS_RCNN}/{tipo}.pth", map_location="cpu", weights_only=True))
    return m.eval()

class Detector:
    """Interfaz común para los tres modelos: predecir(imagen PIL) -> cajas, confianzas y etiquetas."""
    def __init__(self, nombre, modelo, es_yolo, ruta_pesos):
        self.nombre, self.modelo, self.es_yolo, self.disp = nombre, modelo, es_yolo, "cpu"
        self.mb = os.path.getsize(ruta_pesos) / 1e6
        self.parametros = sum(p.numel() for p in (modelo.model if es_yolo else modelo).parameters())
    def a(self, disp):
        self.disp = disp
        if not self.es_yolo: self.modelo.to(disp)
        return self
    @torch.no_grad()
    def predecir(self, img, conf_min=0.001):
        if self.es_yolo:
            r = self.modelo.predict(img, conf=conf_min, imgsz=640, device=self.disp, verbose=False)[0]
            return {"boxes": r.boxes.xyxy.cpu(), "scores": r.boxes.conf.cpu(), "labels": r.boxes.cls.cpu().long() + 1}
        s = self.modelo([pil_to_tensor(img).float().div(255).to(self.disp)])[0]
        return {"boxes": s["boxes"].cpu(), "scores": s["scores"].cpu(), "labels": s["labels"].cpu()}

def contar_aciertos(pred, real, umbral_score=0.5, umbral_iou=0.5):
    k = pred["scores"] >= umbral_score
    cajas_p, clases_p, cajas_r, clases_r = pred["boxes"][k], pred["labels"][k], real["boxes"], real["labels"]
    emparejado, aciertos = torch.zeros(len(cajas_r), dtype=torch.bool), 0
    if len(cajas_p) and len(cajas_r):
        ious = box_iou(cajas_p, cajas_r)
        for i in range(len(cajas_p)):                 # voraz, por confianza descendente
            iou_i = ious[i].clone(); iou_i[(clases_r != clases_p[i]) | emparejado] = -1
            j = int(iou_i.argmax())
            if iou_i[j] >= umbral_iou:
                emparejado[j] = True; aciertos += 1
    return aciertos, len(cajas_p) - aciertos, len(cajas_r) - aciertos

def evaluar(det, datos):
    metrica = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    tot = np.zeros(4, int); por_clase = {c: np.zeros(4, int) for c in (1, 2)}; preds = []
    for d in datos:
        p = det.predecir(d["img"]); preds.append(p)
        metrica.update([p], [{"boxes": d["boxes"], "labels": d["labels"]}])
        a, fp, fn = contar_aciertos(p, d); tot += [len(d["labels"]), a, fp, fn]
        for c in (1, 2):
            kp, kr = p["labels"] == c, d["labels"] == c
            ac, fpc, fnc = contar_aciertos({k: v[kp] for k, v in p.items()}, {"boxes": d["boxes"][kr], "labels": d["labels"][kr]})
            por_clase[c] += [int(kr.sum()), ac, fpc, fnc]
    r = metrica.compute()
    ap_clase = {ETIQUETAS[int(c)]: float(v) for c, v in zip(r["classes"].tolist(), r["map_per_class"].tolist())}
    return {"mAP@0.5": float(r["map_50"]), "mAP@0.75": float(r["map_75"]), "mAP@[.5:.95]": float(r["map"]),
            "aciertos": int(tot[1]), "reales": int(tot[0]), "FP": int(tot[2]), "no detectados": int(tot[3]),
            "vaca": por_clase[1], "AP vaca": ap_clase.get("vaca", float("nan")), "preds": preds}

def medir_ms(det, datos):
    for d in datos[:2]: det.predecir(d["img"], 0.5)
    if det.disp == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for d in datos: det.predecir(d["img"], 0.5)
    if det.disp == "cuda": torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / len(datos)

conjuntos = {"prueba": leer_conjunto("test"), "escena nueva": leer_conjunto("escena_nueva")}
detectores = [Detector("YOLO11n", YOLO(PESOS_YOLO), True, PESOS_YOLO),
              Detector("Faster R-CNN", crear_rcnn("faster"), False, f"{DIR_MODELOS_RCNN}/faster.pth"),
              Detector("Mask R-CNN", crear_rcnn("mask"), False, f"{DIR_MODELOS_RCNN}/mask.pth")]

resultados = {}
for det in detectores:
    det.a(DISPOSITIVO)
    res = {nombre: evaluar(det, datos) for nombre, datos in conjuntos.items()}
    res["ms GPU"] = medir_ms(det, conjuntos["prueba"]) if DISPOSITIVO == "cuda" else float("nan")
    det.a("cpu"); torch.set_num_threads(4)
    res["ms CPU"] = medir_ms(det, conjuntos["prueba"][:10])
    resultados[det.nombre] = res
    print(f"{det.nombre}: listo")

# %%
filas = []
for nombre, det in zip(resultados, detectores):
    r = resultados[nombre]
    filas.append({"modelo": nombre, "parámetros (M)": round(det.parametros / 1e6, 1), "pesos (MB)": round(det.mb, 1),
                  **{f"{c} mAP@0.5": round(r[c]["mAP@0.5"], 3) for c in conjuntos},
                  **{f"{c} mAP@[.5:.95]": round(r[c]["mAP@[.5:.95]"], 3) for c in conjuntos},
                  **{f"{c} aciertos / FP": f"{r[c]['aciertos']}/{r[c]['reales']} · {r[c]['FP']} FP" for c in conjuntos},
                  "ms por imagen GPU": round(r["ms GPU"], 1), "ms por imagen CPU (4 hilos)": round(r["ms CPU"], 1)})
tabla_general = pd.DataFrame(filas).set_index("modelo").T
tabla_general

# %% [markdown]
# **Solo la clase `vaca`**, que es la que alimenta el cerco (aciertos sobre vacas reales, falsas vacas y AP@[.5:.95] de la clase):

# %%
filas = []
for nombre in resultados:
    fila = {"modelo": nombre}
    for c in conjuntos:
        v = resultados[nombre][c]["vaca"]
        fila[f"{c}: vacas detectadas"] = f"{v[1]}/{v[0]}"
        fila[f"{c}: falsas vacas"] = int(v[2])
        fila[f"{c}: AP vaca [.5:.95]"] = round(resultados[nombre][c]["AP vaca"], 3)
    filas.append(fila)
tabla_vaca = pd.DataFrame(filas).set_index("modelo")
tabla_vaca

# %%
fig, ejes = plt.subplots(1, 3, figsize=(17, 4.5))
nombres = list(resultados)
x = np.arange(len(nombres))
for k, c in enumerate(conjuntos):
    ejes[0].bar(x + (k - 0.5) * 0.35, [resultados[n][c]["mAP@0.5"] for n in nombres], 0.35, label=c)
ejes[0].set_xticks(x, nombres); ejes[0].set_ylim(0, 1); ejes[0].set_title("mAP@0.5 (todas las clases)"); ejes[0].legend()
for k, c in enumerate(conjuntos):
    ejes[1].bar(x + (k - 0.5) * 0.35, [resultados[n][c]["vaca"][2] for n in nombres], 0.35, label=c)
ejes[1].set_xticks(x, nombres); ejes[1].set_title("Falsas vacas (confianza ≥ 0,5)"); ejes[1].legend()
ejes[2].bar(nombres, [resultados[n]["ms CPU"] for n in nombres], color=["tab:green", "tab:gray", "tab:gray"])
ejes[2].set_yscale("log"); ejes[2].set_title("Tiempo por imagen en CPU (ms, escala log)")
for i, n in enumerate(nombres):
    ejes[2].text(i, resultados[n]["ms CPU"] * 1.1, f"{resultados[n]['ms CPU']:.0f}", ha="center")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Ejemplos en la escena nueva** (confianza ≥ 0,5; verde: vaca, naranja: otro animal). Se ven los aciertos y los errores típicos de cada modelo.

# %%
def mostrar_predicciones(indices, conjunto="escena nueva"):
    fig, ejes = plt.subplots(len(indices), len(detectores), figsize=(4.2 * len(detectores), 6.6 * len(indices)))
    for fila, i in enumerate(indices):
        d = conjuntos[conjunto][i]
        for col, det in enumerate(detectores):
            p = resultados[det.nombre][conjunto]["preds"][i]
            img = np.array(d["img"]).copy()
            for caja, et, s in zip(p["boxes"], p["labels"], p["scores"]):
                if s < 0.5: continue
                x1, y1, x2, y2 = map(int, caja)
                color = (60, 200, 60) if int(et) == 1 else (230, 140, 40)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 5)
                cv2.putText(img, f"{ETIQUETAS[int(et)]} {s:.2f}", (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            a, fp, fn = contar_aciertos(p, d)
            ejes[fila, col].imshow(img); ejes[fila, col].axis("off")
            ejes[fila, col].set_title(f"{det.nombre} | aciertos {a}/{len(d['labels'])}, FP {fp}", fontsize=10)
    plt.tight_layout(); plt.show()

mostrar_predicciones([0, 4, 8])

# %% [markdown]
# **Matriz de confusión de YOLO11n en validación** (la genera Ultralytics al final del entrenamiento):

# %%
plt.figure(figsize=(7, 6))
plt.imshow(Image.open(f"{TRABAJO}/modelos/yolo11n_cerco/confusion_matrix_normalized.png")); plt.axis("off"); plt.show()

# %% [markdown]
# ### Lectura de los resultados
#
# * **En la clase vaca, YOLO11n iguala o supera a los R-CNN.** Tiene el AP@[.5:.95] de vaca más alto, lo que indica cajas mejor ajustadas, y la menor cantidad de **falsas vacas** en la escena nueva. Pierde a lo sumo una vaca de 20 en esa escena.
# * **Su debilidad es la clase distractora en la escena nueva:** con confianza ≥ 0,5 detecta pocos `otro_animal`. Para el cerco esto pesa poco: un animal que no es vaca y no se detecta no genera alarma; lo grave sería confundirlo con vaca, y eso ocurre poco.
# * **Mask R-CNN es el más preciso en general:** tiene el mAP@0.5 más alto en prueba y, en la ejecución de referencia, también en la escena nueva. Pero es el más pesado.
# * **Velocidad:** YOLO11n es del orden de **50 veces más rápido en CPU** y unas 30 veces más liviano. A unas decenas de milisegundos por imagen en una CPU de portátil, en una Raspberry Pi es viable a algunos cuadros por segundo (la cifra real queda por medir); los R-CNN, a unos 3 s por imagen en CPU, no sirven en el borde.
# * **Umbral de confianza:** se fijó en 0,5 con el conjunto de validación (allí 0,3 y 0,5 detectan lo mismo y 0,5 da menos falsos positivos). La escena nueva no se usó para elegirlo.
# * **Variación entre ejecuciones.** La ejecución de referencia es la de una RTX 4060 local. El entrenamiento usa semilla 42, pero en otra GPU las cifras de YOLO11n cambian un poco, porque algunas operaciones de cuDNN no son deterministas. Los R-CNN no se reentrenan y dan las mismas cifras.
#   * En una T4 de Colab (2026-11-30), YOLO11n dio en prueba mAP@0.5 0,928 y 40/45 aciertos con 3 FP.
#   * En la escena nueva dio 25/44 con 1 FP y 20/20 vacas con 1 falsa vaca.
#   * Su mAP@0.5 en la escena nueva subió a 0,952, frente a 0,776 en la RTX 4060. Esa escena tiene solo 10 imágenes, así que su mAP varía mucho entre ejecuciones.
#   * La conclusión no cambia: en la clase vaca, YOLO11n sigue igual o mejor que los R-CNN.
#
# **Decisión:** para la tarea del sistema (contar vacas y ubicar sus patas en tiempo real, en un dispositivo sin GPU) elegimos **YOLO11n**.

# %% [markdown]
# # 8. Fase 6 — Interpretación y aplicación: el cerco virtual funcionando
#
# Aquí la salida del modelo **alimenta una decisión**. Para cada cuadro del video:
#
# 1. YOLO11n detecta animales (confianza ≥ 0,5) y nos quedamos con la clase `vaca`.
# 2. El **punto de apoyo** de cada vaca es el centro inferior de su caja (las patas), porque es lo que toca el suelo del potrero.
# 3. **Regla de zona:** `cv2.pointPolygonTest` dice si ese punto está dentro del polígono de la zona permitida.
# 4. **Alerta:** se dispara si alguna vaca lleva fuera al menos 5 cuadros seguidos, para no alertar por un parpadeo del detector.
# 5. **Telemetría:** un mensaje JSON por segundo con el conteo, las vacas dentro y fuera y el estado de alerta; es el mensaje que la Raspberry Pi publicaría por MQTT al aplicativo web.
#
# La zona permitida se define con puntos normalizados (0 a 1) sobre la imagen; en el campo se dibujaría una sola vez al instalar la cámara.

# %%
ZONA = [(0.10, 0.18), (0.60, 0.18), (0.60, 0.97), (0.04, 0.97)]     # zona permitida (mitad izquierda del corral)
UMBRAL, N_CUADROS = 0.5, 5
VERDE, ROJO, GRIS = (60, 200, 60), (40, 40, 230), (170, 170, 170)

def cerco_virtual(pesos, entrada, salida, telemetria, ancho_max=960):
    modelo = YOLO(pesos)
    cap = cv2.VideoCapture(entrada); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    escritor = zona = None; racha, n, t_modelo, mensajes, muestras = 0, 0, 0.0, [], []
    while True:
        ok, cuadro = cap.read()
        if not ok: break
        alto, ancho = cuadro.shape[:2]
        if ancho > ancho_max:
            cuadro = cv2.resize(cuadro, (ancho_max, int(alto * ancho_max / ancho))); alto, ancho = cuadro.shape[:2]
        if zona is None:
            zona = np.array([[int(x * ancho), int(y * alto)] for x, y in ZONA], np.int32)
            escritor = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
        t0 = time.perf_counter()
        r = modelo.predict(cuadro, conf=UMBRAL, imgsz=640, verbose=False)[0]
        t_modelo += time.perf_counter() - t0
        capa = cuadro.copy(); cv2.fillPoly(capa, [zona], (90, 160, 90))
        cuadro = cv2.addWeighted(capa, 0.18, cuadro, 0.82, 0); cv2.polylines(cuadro, [zona], True, VERDE, 2)
        vacas = fuera = 0
        for caja, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, caja)
            if modelo.names[int(c)] != "vaca":                                    # filtro de clase
                cv2.rectangle(cuadro, (x1, y1), (x2, y2), GRIS, 1); continue
            vacas += 1
            patas = ((x1 + x2) // 2, y2)                                          # punto de apoyo
            adentro = cv2.pointPolygonTest(zona.reshape(-1, 1, 2), (float(patas[0]), float(patas[1])), False) >= 0
            fuera += not adentro
            color = VERDE if adentro else ROJO
            cv2.rectangle(cuadro, (x1, y1), (x2, y2), color, 2); cv2.circle(cuadro, patas, 5, color, -1)
            cv2.putText(cuadro, f"vaca {s:.2f} {'dentro' if adentro else 'FUERA'}", (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        racha = racha + 1 if fuera else 0
        alerta = racha >= N_CUADROS
        cv2.rectangle(cuadro, (0, 0), (ancho, 34), (30, 30, 30), -1)
        cv2.putText(cuadro, f"Vacas: {vacas}   Dentro: {vacas - fuera}   Fuera: {fuera}", (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if alerta:
            cv2.rectangle(cuadro, (0, alto - 40), (ancho, alto), ROJO, -1)
            cv2.putText(cuadro, "ALERTA: vaca fuera de la zona permitida", (10, alto - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        escritor.write(cuadro)
        if n % max(1, round(fps)) == 0:
            mensajes.append({"t_s": round(n / fps, 1), "vacas": vacas, "dentro": vacas - fuera, "fuera": fuera, "alerta": bool(alerta)})
        if n in (10, 300, 590): muestras.append(cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB))
        n += 1
    cap.release(); escritor.release()
    pathlib.Path(telemetria).write_text("\n".join(json.dumps(m) for m in mensajes) + "\n")
    print(f"{n} cuadros | modelo: {1000 * t_modelo / n:.1f} ms por cuadro en {DISPOSITIVO} | {len(mensajes)} mensajes de telemetría")
    return mensajes, muestras

mensajes, muestras = cerco_virtual(PESOS_YOLO, VIDEO, f"{DIR_RESULTADOS}/demo_cerco_virtual.mp4", f"{DIR_RESULTADOS}/telemetria.jsonl")
fig, ejes = plt.subplots(1, len(muestras), figsize=(7 * len(muestras), 4.5))
for eje, m in zip(np.atleast_1d(ejes), muestras):
    eje.imshow(m); eje.axis("off")
plt.suptitle("Cerco virtual: zona permitida, vacas dentro (verde) y fuera (rojo), conteo y alerta"); plt.tight_layout(); plt.show()

# %%
telemetria = pd.DataFrame(mensajes)
print("Primeros mensajes de telemetría (JSON por segundo):")
print("\n".join(json.dumps(m) for m in mensajes[:3]))
fig, eje = plt.subplots(figsize=(12, 3.5))
eje.step(telemetria["t_s"], telemetria["vacas"], where="post", label="vacas detectadas")
eje.step(telemetria["t_s"], telemetria["fuera"], where="post", label="vacas fuera", color="tab:red")
eje.fill_between(telemetria["t_s"], 0, telemetria["alerta"] * telemetria["vacas"].max(), step="post", alpha=0.12, color="red", label="alerta activa")
eje.set_xlabel("tiempo (s)"); eje.set_ylabel("cantidad"); eje.set_title("Lo que vería el aplicativo web"); eje.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **Qué aporta al caso de estudio.** El mayordomo no necesita mirar el video: recibe el **conteo** y una **alerta** cuando una vaca queda fuera de la zona, y el aplicativo conserva el historial. El modelo es pequeño (5,5 MB) y rápido en CPU, compatible con procesar en el propio dispositivo y enviar solo unos bytes de telemetría por segundo, en lugar de transmitir video.
#
# **Errores observados en la demo.** En algunos cuadros la oveja blanca se detecta como vaca (el conteo sube de 2 a 3) y el pasto del borde aparece como `otro_animal`. Son confusiones de color y forma esperables con solo dos modelos de vaca en el dataset.

# %% [markdown]
# # 9. Discusión, limitaciones y trabajo futuro
#
# **Limitaciones.**
# * **Brecha de dominio:** figuras de juguete en una maqueta, con solo dos modelos de vaca Holstein. Un potrero real tiene otras razas, iluminación cambiante, distancias mayores y oclusiones.
# * **Dataset pequeño** (128 imágenes de entrenamiento) y **una sola escena nueva** para medir generalización.
# * **No se midió en la Raspberry Pi**: el tiempo en CPU de portátil es solo una aproximación.
# * La telemetría está **simulada** en un archivo; no hay broker MQTT ni aplicativo web en funcionamiento.
# * La regla de las patas supone cámara cenital u oblicua; con mucha perspectiva habría que mapear la imagen al plano del suelo (homografía).
#
# **Mejoras y trabajo futuro.**
# * Capturar video real de potrero (distintas razas, día, noche e infrarrojo) y anotarlo con el mismo flujo semiautomático.
# * Usar modelos de difusión para generar escenas difíciles (noche, lluvia) como datos adicionales, separándolos siempre de la prueba (lo exploramos en la actividad de difusión del curso).
# * Exportar YOLO11n a ONNX o NCNN, medir FPS en la Raspberry Pi e integrar MQTT y el aplicativo web.
# * Agregar seguimiento (por ejemplo ByteTrack) para contar cada vaca una sola vez y saber **cuál** salió.
# * Reintroducir las clases `persona` y `vehículo` para seguridad del predio.

# %% [markdown]
# # 10. Conclusiones
#
# * Construimos un pipeline de extremo a extremo para un **cerco virtual con cámara fija**: datos propios anotados, un detector ajustado, una regla de zona, una alerta y telemetría.
# * La comparación con los mismos datos mostró que **YOLO11n** ofrece, en la clase que importa (vaca), una precisión igual o mejor que Faster R-CNN y Mask R-CNN, con menos falsas alarmas, y es del orden de **50 veces más rápido en CPU** y 30 veces más liviano. Por eso es la elección para un sistema embebido.
# * La salida del modelo no se queda en una visualización: decide si cada vaca está dentro o fuera y dispara una alerta útil para el usuario.
# * El paso siguiente es pasar de la maqueta al potrero: datos reales, medición en la Raspberry Pi e integración con el aplicativo.
#
# ## Referencias
#
# * Jocher, G., y Qiu, J. (2024). *Ultralytics YOLO11*. https://github.com/ultralytics/ultralytics
# * Ren, S., He, K., Girshick, R., y Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*.
# * He, K., Gkioxari, G., Dollár, P., y Girshick, R. (2017). Mask R-CNN. *ICCV*.
# * Ronneberger, O., Fischer, P., y Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
# * Ravi, N., et al. (2024). SAM 2: Segment Anything in Images and Videos. Meta AI.
# * Material del curso Visión Computacional con Deep Learning (UAO, 2026-2), laboratorio 2 y actividades de clase.
