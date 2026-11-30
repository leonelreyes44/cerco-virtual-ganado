# Cerco virtual para ganado con visión computacional

Proyecto final de **Visión Computacional con Deep Learning**, Especialización en Inteligencia Artificial, Universidad Autónoma de Occidente (2026-2). Profesor: Nicolas Llanos Neuta.

**Equipo:** Leonel Mauricio Reyes Rodríguez · Karolain Duque

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonelreyes44/cerco-virtual-ganado/blob/main/Proyecto_Final_Cerco_Virtual.ipynb)

![Demo del cerco virtual](resultados/demo_cuadro.jpg)

## Problema

En el Valle del Cauca se registraron 1.438 casos de hurto de ganado entre 2010 y 2019. Vigilar un potrero exige recorrerlo a pie o a caballo, y una cerca física no avisa cuando un animal sale. No encontramos en Cali ni en el Valle proyectos de visión por cámara para vigilar ganado.

**Propuesta:** una cámara fija observa el corral y un detector ubica cada vaca. Una regla geométrica decide si sus patas están dentro o fuera de una zona permitida, dibujada sobre la imagen. Si una vaca permanece fuera, el sistema emite una alerta y publica telemetría (conteo, dentro, fuera) para un aplicativo remoto.

## Pipeline

![Pipeline del cerco virtual](figuras/pipeline_cerco_virtual.png)

A la izquierda está lo que corre cuadro a cuadro junto a la cámara; a la derecha, el entrenamiento, que se hace una sola vez y entrega los pesos. El diagrama se genera con `dibujar_pipeline.py`.

## Datos

* Dataset propio: **182 imágenes y 406 objetos** de las clases `vaca` y `otro_animal`. Son figuras a escala fotografiadas desde arriba y anotadas con polígonos en makesense.
* Partición reproducible (semilla 42), la misma del laboratorio 2: 128 imágenes de entrenamiento, 27 de validación y 27 de prueba.
* **Escena nueva:** 10 imágenes con 44 objetos de una escena que el modelo no vio.

## Resultados

Los tres detectores están preentrenados en COCO y ajustados con el dataset propio. Se evalúan sobre las mismas imágenes. "Aciertos" cuenta las detecciones con confianza ≥ 0,5, la misma clase e IoU ≥ 0,5.

| Modelo | Parámetros | Pesos | Prueba mAP@0.5 | Prueba mAP@[.5:.95] | Prueba aciertos / FP | Escena nueva mAP@0.5 | Escena nueva aciertos / FP | CPU por imagen |
|---|---|---|---|---|---|---|---|---|
| **YOLO11n** | 2,6 M | 5,5 MB | 0,926 | **0,770** | 38/45, 3 FP | 0,776 | 23/44, 2 FP | **58 a 71 ms** |
| Faster R-CNN | 41,4 M | 166 MB | 0,903 | 0,660 | 40/45, 11 FP | 0,790 | 36/44, 18 FP | ~3,1 s |
| Mask R-CNN | 44,0 M | 176 MB | **0,936** | 0,765 | 41/45, 6 FP | **0,900** | 37/44, 9 FP | ~3,6 s |

**Solo la clase `vaca`**, que es la que usa el cerco:

| Modelo | Prueba | Escena nueva | AP@[.5:.95] de vaca (prueba / escena nueva) |
|---|---|---|---|
| **YOLO11n** | 13/14, 1 FP | 19/20, **2 FP** | **0,853 / 0,829** |
| Faster R-CNN | 13/14, 3 FP | 20/20, 5 FP | 0,705 / 0,663 |
| Mask R-CNN | 14/14, 1 FP | 20/20, 7 FP | 0,818 / 0,825 |

**Elegimos YOLO11n** por estas razones:

* En la clase vaca iguala o supera a los R-CNN, con menos falsas alarmas.
* Es unas 50 veces más rápido en CPU y unas 30 veces más liviano, lo que lo hace viable en un sistema embebido.

**Su debilidad es la clase distractora:** en la escena nueva detecta solo 4 de 24 `otro_animal`. Para el cerco eso pesa poco, porque un animal que no se detecta no genera alarma.

**Reproducibilidad.** Las cifras de arriba son de la ejecución de referencia, en una RTX 4060 local. El notebook también se ejecutó completo en Colab con una T4 el 2026-11-30, sin errores y en unos 5 minutos. Allí YOLO11n, reentrenado con la misma semilla, dio:

* en prueba, mAP@0.5 de 0,928 y 40/45 aciertos con 3 FP;
* en la escena nueva, 25/44 aciertos con 1 FP y 20/20 vacas con 1 falsa vaca.

Las cifras cambian porque algunas operaciones de cuDNN no son deterministas. La escena nueva tiene solo 10 imágenes, así que su mAP varía bastante entre ejecuciones. Los R-CNN no se reentrenan y dan las mismas cifras.

## Estructura

| Archivo | Qué hace |
|---|---|
| `Proyecto_Final_Cerco_Virtual.ipynb` | Notebook completo, sin salidas, para ejecutar en Colab |
| `Proyecto_Final_Cerco_Virtual_ejecutado.ipynb` | El mismo notebook con todas las salidas y figuras |
| `coco_a_yolo.py` | Convierte las anotaciones COCO (polígonos) a YOLO con la partición del laboratorio |
| `entrenar_yolo.py` | Ajuste fino de YOLO11n: 60 épocas, imagen de 640, semilla 42 |
| `comparar_modelos.py` | Compara YOLO11n, Faster R-CNN y Mask R-CNN; escribe `resultados/comparacion.json` |
| `cerco_virtual.py` | Sistema completo sobre un video: detección, zona, alerta y telemetría |
| `modelos/yolo11n_cerco_best.pt` | Pesos entrenados de YOLO11n (5,5 MB) |
| `modelos/yolo11n_cerco/` | Curvas de entrenamiento, matriz de confusión y configuración |
| `resultados/` | Comparación (`comparacion.json`), video de la demo y telemetría (`telemetria.jsonl`) |
| `resumen_resultados.md` | Tablas y lectura de los resultados |
| `notebook_fuente.py`, `armar_notebook.py` | Fuente del notebook en formato *percent* y el script que lo arma |
| `dibujar_pipeline.py`, `figuras/` | Script y figura del diagrama del pipeline |

Los datos y los pesos de Faster y Mask R-CNN pesan unos 330 MB. Superan el límite de GitHub, así que están en el [release v1.0](https://github.com/leonelreyes44/cerco-virtual-ganado/releases/tag/v1.0) como `datos_lab_deteccion.zip`. El notebook los descarga solo.

## Cómo ejecutarlo

**En Colab:**

1. Abre el notebook con el botón de arriba.
2. Elige *Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)*.
3. Ejecuta todas las celdas. El entrenamiento tarda unos 6 a 8 minutos.

**En local:**

```bash
pip install -r requirements.txt
# descomprimir datos_lab_deteccion.zip en ./lab_deteccion
python coco_a_yolo.py lab_deteccion/dataset lab_deteccion/validacion datos_yolo
python entrenar_yolo.py datos_yolo/datos.yaml modelos
python comparar_modelos.py datos_yolo modelos/yolo11n_cerco_best.pt lab_deteccion/modelos resultados/comparacion.json
python cerco_virtual.py modelos/yolo11n_cerco_best.pt lab_deteccion/mi_video.mp4 resultados/demo_cerco_virtual.mp4 resultados/telemetria.jsonl "0.1,0.18;0.6,0.18;0.6,0.97;0.04,0.97"
```

## Limitaciones y trabajo futuro

* Son figuras de juguete y solo hay 2 modelos de vaca Holstein, así que existe brecha de dominio con vacas reales.
* El dataset es pequeño: 128 imágenes de entrenamiento y una sola escena nueva.
* La velocidad en la Raspberry Pi no se ha medido; la cifra en CPU del portátil es una aproximación.
* La telemetría se simula con un archivo JSONL; no hay un broker MQTT real.
* Errores vistos en la demo: la oveja blanca a veces sale como vaca, y el pasto del borde sale como `otro_animal`.
* **Siguientes pasos:**
  * capturar vacas reales en varias condiciones de luz;
  * exportar el modelo a ONNX o NCNN y medir en la Pi;
  * conectar un broker MQTT y el aplicativo web.
