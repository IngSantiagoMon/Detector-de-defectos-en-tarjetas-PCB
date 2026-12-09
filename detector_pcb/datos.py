"""Descarga y preparación del dataset DeepPCB en formato YOLO.

DeepPCB trae, por cada muestra:
  - XXXX_test.jpg  imagen inspeccionada (640x640, con defectos)
  - XXXX_temp.jpg  plantilla sin defectos de la misma zona
  - XXXX.txt       una línea por defecto: x1 y1 x2 y2 tipo

YOLO espera una carpeta por partición con images/ y labels/, y en cada
etiqueta: clase cx cy w h (normalizados entre 0 y 1).
"""

from __future__ import annotations

import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .clases import NOMBRES_EN, id_deeppcb_a_yolo

URL_DEEPPCB = "https://github.com/tangsanli5201/DeepPCB.git"
TAM_IMAGEN = 640


@dataclass
class Caja:
    x1: float
    y1: float
    x2: float
    y2: float
    clase: int  # índice YOLO (0..5)


@dataclass
class Muestra:
    imagen: Path      # *_test.jpg
    plantilla: Path   # *_temp.jpg
    anotacion: Path   # *.txt


def descargar_deeppcb(destino: Path) -> Path:
    """Clona el repositorio de DeepPCB si aún no existe. Devuelve la carpeta PCBData."""
    destino = Path(destino)
    pcbdata = destino / "PCBData"
    if pcbdata.exists():
        return pcbdata
    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando DeepPCB en {destino} (unos 220 MB)...")
    subprocess.run(["git", "clone", "--depth", "1", URL_DEEPPCB, str(destino)], check=True)
    return pcbdata


def leer_anotacion(ruta: Path) -> list[Caja]:
    """Lee un archivo de anotación de DeepPCB (acepta espacios o comas)."""
    cajas = []
    for linea in Path(ruta).read_text().splitlines():
        linea = linea.strip()
        if not linea:
            continue
        partes = linea.replace(",", " ").split()
        if len(partes) != 5:
            raise ValueError(f"Línea mal formada en {ruta}: {linea!r}")
        x1, y1, x2, y2, tipo = (int(float(p)) for p in partes)
        cajas.append(Caja(x1, y1, x2, y2, id_deeppcb_a_yolo(tipo)))
    return cajas


def caja_a_yolo(caja: Caja, ancho: int = TAM_IMAGEN, alto: int = TAM_IMAGEN) -> str:
    """Convierte una caja en píxeles a una línea de etiqueta YOLO."""
    cx = (caja.x1 + caja.x2) / 2 / ancho
    cy = (caja.y1 + caja.y2) / 2 / alto
    w = (caja.x2 - caja.x1) / ancho
    h = (caja.y2 - caja.y1) / alto
    return f"{caja.clase} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def leer_lista(pcbdata: Path, archivo: str) -> list[Muestra]:
    """Lee trainval.txt o test.txt (la partición oficial de DeepPCB)."""
    muestras = []
    for linea in (pcbdata / archivo).read_text().splitlines():
        if not linea.strip():
            continue
        img_rel, ann_rel = linea.split()
        base = pcbdata / img_rel  # .../20085000.jpg (este archivo no existe tal cual)
        imagen = base.with_name(base.stem + "_test.jpg")
        plantilla = base.with_name(base.stem + "_temp.jpg")
        muestras.append(Muestra(imagen, plantilla, pcbdata / ann_rel))
    return muestras


def preparar_yolo(pcbdata: Path, salida: Path, frac_val: float = 0.1, semilla: int = 42) -> Path:
    """Crea el dataset en formato YOLO y devuelve la ruta del data.yaml.

    Usa la partición oficial: 1.000 imágenes de entrenamiento (de las que
    separa un 10 % para validación) y 500 de prueba que el modelo nunca ve.
    """
    pcbdata, salida = Path(pcbdata), Path(salida)
    trainval = leer_lista(pcbdata, "trainval.txt")
    test = leer_lista(pcbdata, "test.txt")

    rng = random.Random(semilla)
    rng.shuffle(trainval)
    n_val = int(len(trainval) * frac_val)
    particiones = {"val": trainval[:n_val], "train": trainval[n_val:], "test": test}

    if salida.exists():
        shutil.rmtree(salida)
    for nombre, muestras in particiones.items():
        (salida / nombre / "images").mkdir(parents=True)
        (salida / nombre / "labels").mkdir(parents=True)
        for m in muestras:
            nombre_base = m.anotacion.stem
            shutil.copy(m.imagen, salida / nombre / "images" / f"{nombre_base}.jpg")
            lineas = [caja_a_yolo(c) for c in leer_anotacion(m.anotacion)]
            (salida / nombre / "labels" / f"{nombre_base}.txt").write_text("\n".join(lineas) + "\n")
        print(f"  {nombre}: {len(muestras)} imágenes")

    yaml = salida / "data.yaml"
    nombres = "\n".join(f"  {i}: {n}" for i, n in enumerate(NOMBRES_EN))
    yaml.write_text(
        f"path: {salida.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"names:\n{nombres}\n"
    )
    return yaml
