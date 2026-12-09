"""Método clásico de visión por computador: comparar contra la plantilla.

En una línea de producción real se suele tener la imagen de una tarjeta
"dorada" (sin defectos). Si la tarjeta inspeccionada está alineada con ella,
basta restar ambas imágenes: donde son distintas hay un posible defecto.

Este método NO necesita entrenamiento, pero tampoco sabe qué TIPO de defecto
encontró. Sirve como línea base para comparar con el modelo de deep learning.
"""

from __future__ import annotations

import cv2
import numpy as np

AREA_MINIMA = 60      # píxeles; descarta ruido de bordes
MARGEN = 4            # píxeles añadidos alrededor de cada caja
# Valores ajustados con 300 imágenes de entrenamiento (nunca con las de prueba).


def detectar_por_plantilla(imagen: np.ndarray, plantilla: np.ndarray) -> list[tuple]:
    """Devuelve cajas (x1, y1, x2, y2, clase=0, confianza=1.0) donde las imágenes difieren."""
    a = cv2.threshold(imagen, 127, 255, cv2.THRESH_BINARY)[1]
    b = cv2.threshold(plantilla, 127, 255, cv2.THRESH_BINARY)[1]
    diff = cv2.absdiff(a, b)
    # Una apertura quita diferencias de 1-2 píxeles por alineación imperfecta;
    # una dilatación une las piezas de un mismo defecto.
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    diff = cv2.dilate(diff, np.ones((3, 3), np.uint8), iterations=4)

    n, _, stats, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
    alto, ancho = imagen.shape[:2]
    cajas = []
    for i in range(1, n):  # 0 es el fondo
        x, y, w, h, area = stats[i]
        if area < AREA_MINIMA:
            continue
        cajas.append((
            max(0, x - MARGEN), max(0, y - MARGEN),
            min(ancho, x + w + MARGEN), min(alto, y + h + MARGEN),
            0, 1.0,
        ))
    return cajas
