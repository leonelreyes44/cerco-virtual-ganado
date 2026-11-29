# Proyecto final: selección de modelo y resultados (2026-11-29)

Cerco virtual para ganado. Decisión: **YOLO11n** como modelo del sistema, comparado con los modelos del laboratorio 2 sobre las mismas imágenes.

## Datos

* Dataset propio del laboratorio 2: 182 imágenes y 406 objetos de las clases `vaca` y `otro_animal`. Son figuras de juguete con polígonos revisados en makesense.
* Se reprodujo la misma partición del laboratorio con la función `dividir()`: `torch.randperm` con semilla 42.
  * entrenamiento: 128 imágenes;
  * validación: 27 imágenes y 63 objetos;
  * prueba: 27 imágenes y 45 objetos (14 vacas y 31 de otros animales).
* **Escena nueva:** las 10 imágenes de validación externa del laboratorio, con 44 objetos (20 vacas y 24 de otros animales). Es una escena que el modelo no vio.
* Conversión de COCO a YOLO: [[coco_a_yolo.py]]. La caja de cada objeto se calcula con los extremos del polígono.

## Entrenamiento de YOLO

* [[entrenar_yolo.py]]: ajuste fino de `yolo11n.pt`, preentrenado en COCO.
* Configuración: 60 épocas, imagen de 640, lote de 16, semilla 42 y paciencia de 25.
* Duró 349 s en la RTX 4060 local.
* Mejor época en validación: mAP@0.5 0,913 y mAP@[.5:.95] 0,770.
* Curvas y matriz de confusión en `modelos/yolo11n_cerco/`. Pesos: `modelos/yolo11n_cerco_best.pt`, de 5,5 MB.

## Comparación

* El script es [[comparar_modelos.py]] y los resultados completos, con el detalle por imagen y por clase, quedan en `resultados/comparacion.json`.
* Faster R-CNN y Mask R-CNN se cargaron de los pesos del laboratorio (`faster.pth` y `mask.pth`, en Drive).
* Sus cifras **coinciden con las del laboratorio**: Faster R-CNN, 0,903 y 40/45; Mask R-CNN, 41/45 en prueba y 37/44 con 9 FP en la escena nueva. Por eso la comparación es directa.
* "Aciertos" usa la misma regla del laboratorio: confianza ≥ 0,5, misma clase e IoU ≥ 0,5.

| Modelo | Parámetros | Pesos | Prueba mAP@0.5 | Prueba mAP@[.5:.95] | Prueba aciertos / FP | Escena nueva mAP@0.5 | Escena nueva aciertos / FP | GPU (RTX 4060) | CPU, 4 hilos |
|---|---|---|---|---|---|---|---|---|---|
| **YOLO11n** | 2,6 M | 5,5 MB | 0,926 | **0,770** | 38/45, 3 FP | 0,776 | 23/44, 2 FP | **21 a 32 ms** | **58 a 71 ms** (~15 FPS) |
| Faster R-CNN | 41,4 M | 166 MB | 0,903 | 0,660 | 40/45, 11 FP | 0,790 | 36/44, 18 FP | 91 ms | 3.119 ms |
| Mask R-CNN | 44,0 M | 176 MB | **0,936** | 0,765 | 41/45, 6 FP | **0,900** | 37/44, 9 FP | 116 ms | 3.600 ms |

**Solo la clase `vaca`**, que es la que usa el cerco (aciertos / reales y falsos positivos de vaca):

| Modelo | Prueba | Escena nueva | AP@[.5:.95] de vaca, prueba / escena nueva |
|---|---|---|---|
| **YOLO11n** | 13/14, 1 FP | 19/20, **2 FP** | **0,853 / 0,829** |
| Faster R-CNN | 13/14, 3 FP | 20/20, 5 FP | 0,705 / 0,663 |
| Mask R-CNN | 14/14, 1 FP | 20/20, 7 FP | 0,818 / 0,825 |

## Lectura

* **Para la vaca, YOLO11n rinde igual o mejor que los R-CNN.**
  * Tiene el AP@[.5:.95] más alto, lo que indica cajas mejor ajustadas.
  * Tiene la menor cantidad de falsas vacas en la escena nueva (2, frente a 5 y 7).
  * Pierde una vaca de 20.
* **Su debilidad es la clase distractora.** En la escena nueva solo detecta 4 de 24 "otros animales". Para el cerco eso pesa poco: un animal que no es vaca y no se detecta no genera alarma. Lo grave sería confundirlo con vaca.
* **Velocidad:** es unas 50 veces más rápido en CPU (63 ms frente a unos 3 s por imagen) y unas 30 veces más liviano.
  * A ~16 FPS en la CPU del portátil, en una Raspberry Pi es viable a algunos cuadros por segundo; la cifra real **queda por medir**.
  * Los R-CNN, a ~0,3 FPS en CPU, no sirven para un sistema en el borde.
* **Umbral:** se mantiene en 0,5, porque en la validación da los mismos aciertos que 0,3 con menos FP (51/63 con 5 FP, frente a 9 FP). En la escena nueva, 0,3 subiría a 28/44 con 6 FP. Esa escena no se usó para elegir el umbral.
* **Conclusión:** el modelo más preciso en general es Mask R-CNN, pero para la tarea del sistema (contar vacas y ubicar sus patas en tiempo real en el borde), **YOLO11n es la mejor opción**.

## Demo del cerco virtual

* [[cerco_virtual.py]] hace la detección con YOLO, se queda solo con `vaca` y toma como punto de apoyo el centro inferior de la caja. Con `cv2.pointPolygonTest` decide si está dentro o fuera de la zona.
* La alerta salta si una vaca está fuera durante 5 cuadros seguidos.
* El script escribe el video anotado y un mensaje JSON por segundo, la telemetría que se enviaría por MQTT.
* Se probó con el video del laboratorio, `mi_video.mp4`: 599 cuadros, 53 ms por cuadro en GPU incluyendo el dibujo. La zona permitida es la mitad izquierda del corral.
* Salidas: `resultados/demo_cerco_virtual.mp4` y `resultados/telemetria.jsonl`.
* **Errores vistos en la demo:**
  * la oveja blanca a veces sale como vaca (en el conteo aparecen 3 vacas en lugar de 2);
  * el pasto del borde sale como `otro_animal`.
* En ese video las vacas casi no se mueven. Para el video del proyecto conviene grabar uno en que una vaca **cruce** el límite.

## Limitaciones

* Son figuras de juguete y solo 2 modelos de vaca Holstein, así que hay brecha de dominio con vacas reales.
* El dataset es pequeño: 128 imágenes de entrenamiento.
* La escena nueva es una sola.
* No se midió en la Raspberry Pi.
* La telemetría se simula con un archivo JSONL; no hay un broker MQTT real.
