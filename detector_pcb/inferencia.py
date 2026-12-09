"""Detección de defectos en una imagen con el modelo entrenado."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .clases import NOMBRES_ES

# Un color (BGR) por tipo de defecto.
COLORES = [
    (40, 40, 220),    # circuito abierto
    (0, 140, 255),    # cortocircuito
    (200, 60, 200),   # mordida de ratón
    (40, 170, 40),    # espuela
    (220, 120, 30),   # cobre espurio
    (30, 200, 200),   # poro
]


def cargar_modelo(ruta_pesos: str | Path):
    from ultralytics import YOLO  # import aquí para que el resto funcione sin ultralytics

    return YOLO(str(ruta_pesos))


def detectar(modelo, imagen: np.ndarray, confianza_min: float = 0.5) -> list[tuple]:
    """Devuelve [(x1, y1, x2, y2, clase, confianza), ...] para una imagen."""
    if imagen.ndim == 2:
        imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    r = modelo.predict(imagen, conf=confianza_min, imgsz=640, verbose=False)[0]
    salida = []
    for (x1, y1, x2, y2), c, p in zip(
        r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()
    ):
        salida.append((x1, y1, x2, y2, int(c), float(p)))
    return salida


def dibujar(imagen: np.ndarray, detecciones: list[tuple]) -> np.ndarray:
    """Dibuja cada defecto con su recuadro, tipo y confianza."""
    lienzo = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR) if imagen.ndim == 2 else imagen.copy()
    for x1, y1, x2, y2, c, p in detecciones:
        color = COLORES[c % len(COLORES)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(lienzo, p1, p2, color, 2)
        texto = f"{NOMBRES_ES[c]} {p:.0%}"
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        y_txt = max(th + 4, p1[1])
        cv2.rectangle(lienzo, (p1[0], y_txt - th - 4), (p1[0] + tw + 4, y_txt), color, -1)
        cv2.putText(lienzo, texto, (p1[0] + 2, y_txt - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return lienzo


def procesar_carpeta(modelo, entrada: Path, salida: Path, confianza_min: float = 0.5) -> Path:
    """Analiza todas las imágenes de una carpeta.

    Guarda cada imagen con los defectos marcados y un informe CSV con una
    fila por defecto encontrado. Devuelve la ruta del CSV.
    """
    entrada, salida = Path(entrada), Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    imagenes = sorted(p for p in entrada.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not imagenes:
        raise FileNotFoundError(f"No hay imágenes en {entrada}")

    ruta_csv = salida / "informe_defectos.csv"
    with ruta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagen", "defecto", "confianza", "x1", "y1", "x2", "y2"])
        for ruta in imagenes:
            img = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
            dets = detectar(modelo, img, confianza_min)
            cv2.imwrite(str(salida / ruta.name), dibujar(img, dets))
            for x1, y1, x2, y2, c, p in dets:
                w.writerow([ruta.name, NOMBRES_ES[c], f"{p:.3f}", int(x1), int(y1), int(x2), int(y2)])
            print(f"  {ruta.name}: {len(dets)} defectos")
    return ruta_csv
