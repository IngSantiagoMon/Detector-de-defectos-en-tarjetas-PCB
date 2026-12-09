"""Evaluación en las 500 imágenes de prueba: modelo YOLO vs. método por plantilla."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

from .clases import NOMBRES_ES
from .datos import leer_anotacion, leer_lista
from .metricas import Resultado, emparejar
from .plantilla import detectar_por_plantilla


def evaluar(pcbdata: Path, modelo=None, confianza_min: float = 0.4) -> dict:
    """Mide ambos métodos con el criterio de DeepPCB (IoU > 0,33).

    - YOLO se evalúa por ubicación Y tipo de defecto.
    - La plantilla solo puede evaluarse por ubicación (no clasifica).
    """
    from .inferencia import detectar

    muestras = leer_lista(Path(pcbdata), "test.txt")
    res_plantilla, res_yolo_ubic, res_yolo = Resultado(), Resultado(), Resultado()
    t_plantilla = t_yolo = 0.0

    for m in muestras:
        img = cv2.imread(str(m.imagen), cv2.IMREAD_GRAYSCALE)
        tpl = cv2.imread(str(m.plantilla), cv2.IMREAD_GRAYSCALE)
        reales = [(c.x1, c.y1, c.x2, c.y2, c.clase) for c in leer_anotacion(m.anotacion)]

        t0 = time.perf_counter()
        dets_p = detectar_por_plantilla(img, tpl)
        t_plantilla += time.perf_counter() - t0
        emparejar(reales, dets_p, usar_clase=False, resultado=res_plantilla)

        if modelo is not None:
            t0 = time.perf_counter()
            dets_y = detectar(modelo, img, confianza_min)
            t_yolo += time.perf_counter() - t0
            emparejar(reales, dets_y, usar_clase=True, resultado=res_yolo)
            emparejar(reales, dets_y, usar_clase=False, resultado=res_yolo_ubic)

    n = len(muestras)
    salida = {
        "imagenes": n,
        "plantilla": res_plantilla,
        "ms_plantilla": 1000 * t_plantilla / n,
    }
    if modelo is not None:
        salida.update(yolo=res_yolo, yolo_ubicacion=res_yolo_ubic, ms_yolo=1000 * t_yolo / n)
    return salida


def tabla_markdown(r: dict) -> str:
    """Resume la evaluación como tablas Markdown (para el README)."""
    def fila(nombre, c, ms=None):
        extra = f" | {ms:.0f} ms" if ms is not None else ""
        return f"| {nombre} | {c.precision:.1%} | {c.recall:.1%} | {c.f1:.1%}{extra} |"

    lineas = [
        "| Método | Precisión | Recall | F1 | Tiempo por imagen (CPU) |",
        "|---|---|---|---|---|",
        fila("Comparación con plantilla (solo ubicación)", r["plantilla"].total, r["ms_plantilla"]),
    ]
    if "yolo" in r:
        lineas.append(fila("YOLO (solo ubicación)", r["yolo_ubicacion"].total, r["ms_yolo"]))
        lineas.append(fila("YOLO (ubicación + tipo de defecto)", r["yolo"].total, r["ms_yolo"]))
        lineas += ["", "| Defecto | Precisión | Recall | F1 |", "|---|---|---|---|"]
        for c in sorted(r["yolo"].por_clase):
            lineas.append(fila(NOMBRES_ES[c].capitalize(), r["yolo"].por_clase[c]))
    return "\n".join(lineas)
