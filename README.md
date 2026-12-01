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

## Segunda iteración: datos sintéticos (modelo v2)

Al probar el cerco en videos nuevos, entre ellos dos generados con IA a partir de tomas del corral, v1 contaba como vaca a otros animales del corral. El conteo subía de 3 a 5 o 6.

**Qué hicimos:**

* Generamos imágenes con IA de corrales vistos desde arriba, con vacas Holstein y los mismos distractores.
* LocateAnything-3B propuso las cajas y revisamos cada imagen. Corregimos la clase en 7 imágenes, agregamos cajas en 2 y descartamos 3.
* Quedaron **62 imágenes, con 93 vacas y 293 otros animales**. 50 van a entrenamiento y 12 quedan como prueba sintética.
* Validación, prueba y escena nueva siguen siendo las mismas imágenes reales.
* Usamos los mismos hiperparámetros y entrenamiento determinista: reentrenar v1 da exactamente las mismas cifras.

"Distractores como vaca" cuenta los `otro_animal` reales tomados por vaca con confianza ≥ 0,5. Es la falsa alarma del cerco.

| Conjunto | Modelo | mAP@0.5 | mAP@[.5:.95] | Aciertos / FP | Vacas (falsas) | Distractores como vaca |
|---|---|---|---|---|---|---|
| Prueba real | v1 | 0,926 | **0,770** | 38/45, 3 FP | 13/14 (1) | 0/31 |
| Prueba real | **v2** | **0,951** | 0,754 | **40/45, 1 FP** | **14/14 (0)** | 0/31 |
| Escena nueva | v1 | 0,776 | 0,585 | 23/44, 2 FP | 19/20 (2) | **0/24** |
| Escena nueva | **v2** | **0,866** | **0,661** | **31/44**, 6 FP | **20/20** (5) | 4/24 |
| Prueba sintética | v1 | 0,562 | | | | 7/64 |
| Prueba sintética | **v2** | **1,000** | | | | **0/64** |

**En los videos generados con IA**, v2 cuenta las vacas que hay: 3 y luego 4 en el primero, 2 en el segundo. v1 contaba 5 o 6 y 3.

**El costo:** en la escena nueva, v2 toma por vaca una oveja blanca echada, vista desde arriba, en 4 imágenes. v1 no la detectaba. El siguiente paso es generar ovejas y cabras echadas.

**El sistema usa v2.** La comparación de los tres detectores de la tabla anterior sigue siendo con v1, porque los R-CNN no se reentrenaron con las sintéticas.

## Estructura

| Archivo | Qué hace |
|---|---|
| `Proyecto_Final_Cerco_Virtual.ipynb` | Notebook completo, sin salidas, para ejecutar en Colab |
| `Proyecto_Final_Cerco_Virtual_ejecutado.ipynb` | El mismo notebook con todas las salidas y figuras |
| `coco_a_yolo.py` | Convierte las anotaciones COCO (polígonos) a YOLO con la partición del laboratorio |
| `entrenar_yolo.py` | Ajuste fino de YOLO11n: 60 épocas, imagen de 640, semilla 42 |
| `comparar_modelos.py` | Compara YOLO11n, Faster R-CNN y Mask R-CNN; escribe `resultados/comparacion.json` |
| `cerco_virtual.py` | Sistema completo sobre un video: detección, zona, alerta y telemetría |
| `anotar_sinteticas.py` | Propone cajas con LocateAnything-3B para las imágenes generadas con IA |
| `armar_dataset_v2.py` | Aplica la revisión manual, separa la prueba sintética y arma `datos_yolo_v2` |
| `evaluar_v1_v2.py` | Compara v1 y v2, incluida la métrica de distractores como vaca; escribe `resultados/comparacion_v1_v2.json` |
| `modelos/yolo11n_cerco_best.pt` | Pesos de YOLO11n v1, solo datos reales (5,5 MB) |
| `modelos_v2/yolo11n_cerco_best.pt` | Pesos de YOLO11n v2, con sintéticas (5,5 MB); es el que usa el sistema |
| `modelos/yolo11n_cerco/`, `modelos_v2/yolo11n_cerco/` | Curvas de entrenamiento, matriz de confusión y configuración |
| `resultados/` | Comparaciones (`comparacion.json`, `comparacion_v1_v2.json`), video de la demo y telemetría (`telemetria.jsonl`) |
| `resumen_resultados.md` | Tablas y lectura de los resultados |
| `notebook_fuente.py`, `armar_notebook.py` | Fuente del notebook en formato *percent* y el script que lo arma |
| `dibujar_pipeline.py`, `figuras/` | Script y figura del diagrama del pipeline |

Los datos y los pesos de Faster y Mask R-CNN pesan unos 330 MB. Superan el límite de GitHub, así que están en el [release v1.0](https://github.com/leonelreyes44/cerco-virtual-ganado/releases/tag/v1.0) como `datos_lab_deteccion.zip`. Las imágenes sintéticas, con sus etiquetas, y los dos videos generados con IA están en el mismo release como `datos_sinteticos.zip` (26 MB). El notebook descarga ambos paquetes solo.

## Cómo ejecutarlo

**En Colab:**

1. Abre el notebook con el botón de arriba.
2. Elige *Entorno de ejecución → Cambiar tipo de entorno → GPU (T4)*.
3. Ejecuta todas las celdas. Cada entrenamiento (v1 y v2) tarda unos 6 a 8 minutos.

**En local:**

```bash
pip install -r requirements.txt
# descomprimir datos_lab_deteccion.zip en ./lab_deteccion
python coco_a_yolo.py lab_deteccion/dataset lab_deteccion/validacion datos_yolo
python entrenar_yolo.py datos_yolo/datos.yaml modelos
python comparar_modelos.py datos_yolo modelos/yolo11n_cerco_best.pt lab_deteccion/modelos resultados/comparacion.json
python cerco_virtual.py modelos/yolo11n_cerco_best.pt lab_deteccion/mi_video.mp4 resultados/demo_cerco_virtual.mp4 resultados/telemetria.jsonl "0.1,0.18;0.6,0.18;0.6,0.97;0.04,0.97"
# modelo v2: descomprimir datos_sinteticos.zip en ./sinteticas
python armar_dataset_v2.py --solo-copiar sinteticas datos_yolo datos_yolo_v2
python entrenar_yolo.py datos_yolo_v2/datos.yaml modelos_v2
python evaluar_v1_v2.py datos_yolo_v2 resultados/comparacion_v1_v2.json v1=modelos/yolo11n_cerco_best.pt v2=modelos_v2/yolo11n_cerco_best.pt
```

## Limitaciones y trabajo futuro

* Son figuras de juguete y solo hay 2 modelos de vaca Holstein, así que existe brecha de dominio con vacas reales.
* El dataset es pequeño: 128 imágenes reales de entrenamiento (178 con las sintéticas) y una sola escena nueva.
* Los datos sintéticos traen sus propios sesgos: v2 confunde una oveja echada con una vaca. Los videos generados tienen artefactos, como una vaca que aparece de la nada.
* La velocidad en la Raspberry Pi no se ha medido; la cifra en CPU del portátil es una aproximación.
* La telemetría se simula con un archivo JSONL; no hay un broker MQTT real.
* Si una vaca sale del cuadro de la cámara, deja de contarse como "fuera" y la alerta se apaga.
* **Siguientes pasos:**
  * generar ovejas y cabras echadas vistas desde arriba;
  * capturar vacas reales en varias condiciones de luz;
  * exportar el modelo a ONNX o NCNN y medir en la Pi;
  * conectar un broker MQTT y el aplicativo web.
