# Detector de defectos en tarjetas PCB con visión por computador

Modelo de deep learning (YOLO) que **encuentra y clasifica defectos en imágenes de tarjetas de circuito impreso (PCB)**. Marca cada defecto con un recuadro y dice de qué tipo es: circuito abierto, cortocircuito, mordida de ratón, espuela, cobre espurio o poro.

Además, el proyecto compara el modelo con un **método clásico de visión por computador**: restar la imagen de la tarjeta contra una plantilla sin defectos. Esta comparación muestra cuándo vale la pena usar IA y cuándo no.

![Ejemplo de detección](docs/ejemplo_deteccion.jpg)

## ¿Por qué importa?

La inspección óptica automática (AOI) es un paso obligatorio en la fabricación de electrónica. Un defecto que no se detecta llega al producto final y termina en una falla en campo. Hacer esta inspección a ojo es lento y depende del cansancio del operario.

## Resultados

Evaluación en las **500 imágenes de prueba** de DeepPCB (3.140 defectos), que el modelo nunca vio durante el entrenamiento:

| Método | Precisión | Recall | F1 | Tiempo por imagen (CPU) |
|---|---|---|---|---|
| Comparación con plantilla (solo ubicación) | 80,1 % | 69,4 % | 74,4 % | 2 ms |
| **YOLO (ubicación + tipo de defecto)** | **92,5 %** | **93,5 %** | **93,0 %** | 85 ms |

- **mAP@0,5 en prueba: 95,3 %.**
- El modelo encuentra **2.937 de los 3.140 defectos** y además dice de qué tipo es cada uno. El método clásico encuentra 2.180, sin saber qué son.
- Con plantilla se dejan pasar **960 defectos**. Con YOLO, **203**.

![Comparación](docs/comparacion.jpg)

**Por tipo de defecto (YOLO):**

| Defecto | Precisión | Recall | F1 |
|---|---|---|---|
| Circuito abierto | 95,7 % | 94,7 % | 95,2 % |
| Cortocircuito | 82,7 % | 83,9 % | 83,3 % |
| Mordida de ratón | 94,6 % | 95,4 % | 95,0 % |
| Espuela | 94,9 % | 92,1 % | 93,5 % |
| Cobre espurio | 96,8 % | 96,8 % | 96,8 % |
| Poro | 89,5 % | 97,7 % | 93,4 % |

El cortocircuito es el defecto más difícil, porque a menudo se confunde con cobre espurio o espuela. La [matriz de confusión](docs/matriz_confusion_prueba.png) muestra estos cruces.

**Cómo se obtuvieron:**
- El umbral de confianza (0,4) se eligió con el conjunto de validación, maximizando F1, nunca con el de prueba.
- Estos resultados salen de un **entrenamiento corto: 15 épocas en CPU**, cerca de 1 hora y 40 minutos. Ver [curvas de entrenamiento](docs/curvas_entrenamiento.png).
- Con 100 épocas en GPU (notebook de Colab incluido) se espera mejorar, sobre todo en cortocircuitos.
- Los autores de DeepPCB reportan un F1 de 98,2 % con su propio modelo.

## Cómo funciona

```
Imagen de la PCB ──► YOLO11n (afinado con DeepPCB) ──► Recuadros + tipo de defecto + confianza
                                                           │
                                                           ▼
                                         Imagen marcada + informe CSV por defecto
```

1. **Datos:** [DeepPCB](https://github.com/tangsanli5201/DeepPCB), 1.500 imágenes de 640×640 px tomadas con una cámara lineal CCD, con unos 10.000 defectos anotados. Se usa la partición oficial: 1.000 imágenes para entrenar (90 % entrenamiento, 10 % validación) y **500 de prueba que el modelo nunca ve**.
2. **Modelo:** YOLO11n preentrenado en COCO, afinado (*transfer learning*) para los 6 tipos de defecto.
3. **Línea base clásica:** binarización, diferencia absoluta con la plantilla, apertura morfológica y componentes conexas (OpenCV). Sus parámetros se ajustaron solo con imágenes de entrenamiento.
4. **Evaluación:** el criterio oficial de DeepPCB. Una detección es correcta si su IoU con un defecto real del mismo tipo es mayor que 0,33.

## Estructura

```
detector_pcb/
├── clases.py       # los 6 tipos de defecto (inglés / español)
├── datos.py        # descarga DeepPCB y lo convierte a formato YOLO
├── plantilla.py    # método clásico: diferencia contra la plantilla
├── metricas.py     # IoU, emparejamiento, precisión, recall y F1
├── inferencia.py   # detección, dibujo de recuadros e informe CSV
├── evaluacion.py   # compara YOLO vs. plantilla en las 500 imágenes de prueba
└── __main__.py     # línea de comandos
modelos/mejor.pt    # modelo entrenado
notebooks/entrenar_en_colab.ipynb   # entrenamiento con GPU gratis
tests/              # pruebas automáticas (pytest)
```

## Cómo usarlo

```bash
pip install -r requirements.txt

# Analizar tus propias imágenes con el modelo incluido
python -m detector_pcb detectar carpeta_con_imagenes/ -o resultados/
#  → resultados/*.jpg (defectos marcados) y resultados/informe_defectos.csv

# Reproducir todo desde cero
python -m detector_pcb preparar      # descarga DeepPCB (~220 MB) y lo convierte
python -m detector_pcb entrenar      # 100 épocas; en CPU tarda horas, mejor usar Colab
python -m detector_pcb evaluar       # tabla comparativa en las 500 imágenes de prueba

pytest                               # pruebas
```

Para entrenar con GPU gratis, abre `notebooks/entrenar_en_colab.ipynb` en Google Colab.

## Limitaciones

- Las imágenes de DeepPCB ya están **binarizadas y alineadas** con su plantilla. En una línea real hace falta un paso previo de captura, alineación (registro de imagen) y umbralización.
- Parte de los defectos de DeepPCB fueron **añadidos artificialmente** por sus autores para tener suficientes ejemplos de cada tipo.
- DeepPCB está pensado para **uso en investigación**. Por eso este repositorio no incluye las imágenes: el comando `preparar` las descarga del repositorio original.

## Tecnologías

Python · PyTorch · Ultralytics YOLO11 · OpenCV · NumPy · pytest · Google Colab

## Créditos

- Dataset: Tang, S. et al. *On-line PCB Defect Detector On A New PCB Defect Dataset* (DeepPCB), 2019.
- Modelo base: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (licencia AGPL-3.0).

## Autor

**David Santiago Moncayo Basante**. Ingeniero Electrónico y Magíster en Ingeniería Electrónica y de Computadores, Universidad de los Andes.
[LinkedIn](https://www.linkedin.com/in/davidsantiagomoncayobasante) · [GitHub](https://github.com/IngSantiagoMon)
