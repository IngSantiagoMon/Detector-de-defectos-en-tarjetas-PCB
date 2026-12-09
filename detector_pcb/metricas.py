"""Métricas de detección con el criterio del benchmark DeepPCB.

Una detección cuenta como correcta si su IoU con una caja real de la misma
clase es mayor que 0,33 (umbral definido por los autores de DeepPCB).
Cada caja real solo puede emparejarse una vez.
"""

from __future__ import annotations

from dataclasses import dataclass, field

UMBRAL_IOU = 0.33


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersección sobre unión de dos cajas (x1, y1, x2, y2)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Conteo:
    vp: int = 0  # verdaderos positivos
    fp: int = 0  # falsos positivos (detecciones de más)
    fn: int = 0  # falsos negativos (defectos no detectados)

    @property
    def precision(self) -> float:
        return self.vp / (self.vp + self.fp) if self.vp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.vp / (self.vp + self.fn) if self.vp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


@dataclass
class Resultado:
    total: Conteo = field(default_factory=Conteo)
    por_clase: dict[int, Conteo] = field(default_factory=dict)

    def clase(self, c: int) -> Conteo:
        return self.por_clase.setdefault(c, Conteo())


def emparejar(
    reales: list[tuple],
    detectadas: list[tuple],
    usar_clase: bool = True,
    umbral: float = UMBRAL_IOU,
    resultado: Resultado | None = None,
) -> Resultado:
    """Empareja detecciones con cajas reales de UNA imagen y acumula el conteo.

    reales:      [(x1, y1, x2, y2, clase), ...]
    detectadas:  [(x1, y1, x2, y2, clase, confianza), ...]
    usar_clase:  si es False solo importa la ubicación (útil para el método
                 por plantilla, que encuentra defectos pero no los clasifica).
    """
    res = resultado or Resultado()
    usadas = [False] * len(reales)
    # Las detecciones más seguras se emparejan primero.
    for det in sorted(detectadas, key=lambda d: -d[5]):
        mejor, idx = 0.0, -1
        for i, real in enumerate(reales):
            if usadas[i] or (usar_clase and real[4] != det[4]):
                continue
            v = iou(det[:4], real[:4])
            if v > mejor:
                mejor, idx = v, i
        c = det[4] if usar_clase else 0
        if idx >= 0 and mejor > umbral:
            usadas[idx] = True
            res.total.vp += 1
            res.clase(c).vp += 1
        else:
            res.total.fp += 1
            res.clase(c).fp += 1
    for i, real in enumerate(reales):
        if not usadas[i]:
            c = real[4] if usar_clase else 0
            res.total.fn += 1
            res.clase(c).fn += 1
    return res
