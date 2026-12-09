import numpy as np
import pytest

from detector_pcb.clases import id_deeppcb_a_yolo
from detector_pcb.datos import Caja, caja_a_yolo, leer_anotacion
from detector_pcb.metricas import emparejar, iou
from detector_pcb.plantilla import detectar_por_plantilla


def test_iou_cajas_iguales_y_separadas():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_conversion_de_clases():
    assert id_deeppcb_a_yolo(1) == 0
    assert id_deeppcb_a_yolo(6) == 5
    with pytest.raises(ValueError):
        id_deeppcb_a_yolo(0)


def test_caja_a_yolo_normaliza():
    assert caja_a_yolo(Caja(0, 0, 640, 640, 2)) == "2 0.500000 0.500000 1.000000 1.000000"


def test_leer_anotacion_con_espacios_y_comas(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("10 20 30 40 1\n50,60,70,80,6\n")
    cajas = leer_anotacion(f)
    assert [(c.x1, c.clase) for c in cajas] == [(10, 0), (50, 5)]


def test_emparejar_cuenta_vp_fp_fn():
    reales = [(0, 0, 10, 10, 0), (50, 50, 60, 60, 1)]
    dets = [(0, 0, 10, 10, 0, 0.9),     # correcta
            (50, 50, 60, 60, 2, 0.8),   # buena ubicación, tipo equivocado
            (100, 100, 110, 110, 0, 0.7)]  # no existe
    r = emparejar(reales, dets, usar_clase=True)
    assert (r.total.vp, r.total.fp, r.total.fn) == (1, 2, 1)
    r2 = emparejar(reales, dets, usar_clase=False)
    assert (r2.total.vp, r2.total.fp, r2.total.fn) == (2, 1, 0)


def test_plantilla_encuentra_defecto_artificial():
    plantilla = np.zeros((640, 640), np.uint8)
    plantilla[100:300, 100:110] = 255          # una pista
    imagen = plantilla.copy()
    imagen[400:420, 400:420] = 255             # cobre que no debería estar
    cajas = detectar_por_plantilla(imagen, plantilla)
    assert len(cajas) == 1
    x1, y1, x2, y2 = cajas[0][:4]
    # La caja debe contener el defecto (DeepPCB anota con cajas holgadas).
    assert x1 <= 400 and y1 <= 400 and x2 >= 420 and y2 >= 420
    assert (x2 - x1) < 60 and (y2 - y1) < 60
