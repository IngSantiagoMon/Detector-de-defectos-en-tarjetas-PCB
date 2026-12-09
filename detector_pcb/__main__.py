"""Uso:

  python -m detector_pcb preparar                     # descarga DeepPCB y lo convierte a formato YOLO
  python -m detector_pcb entrenar --epocas 100        # entrena el modelo (mejor en GPU / Colab)
  python -m detector_pcb evaluar --pesos modelos/mejor.pt
  python -m detector_pcb detectar carpeta_imagenes/ --pesos modelos/mejor.pt -o resultados/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_DEEPPCB = RAIZ / "datos" / "DeepPCB"
DIR_YOLO = RAIZ / "datos" / "pcb_yolo"
PESOS_POR_DEFECTO = RAIZ / "modelos" / "mejor.pt"


def cmd_preparar(a):
    from .datos import descargar_deeppcb, preparar_yolo

    pcbdata = descargar_deeppcb(Path(a.deeppcb))
    yaml = preparar_yolo(pcbdata, Path(a.salida))
    print(f"Listo. Archivo de configuración: {yaml}")


def cmd_entrenar(a):
    from ultralytics import YOLO

    yaml = Path(a.salida_datos) / "data.yaml"
    if not yaml.exists():
        raise SystemExit("Primero ejecuta: python -m detector_pcb preparar")
    modelo = YOLO(a.modelo_base)
    modelo.train(data=str(yaml), epochs=a.epocas, imgsz=640, batch=a.batch,
                 device=a.dispositivo, project=str(RAIZ / "runs"), name="pcb",
                 exist_ok=True, close_mosaic=min(10, max(1, a.epocas // 5)), seed=0)
    mejor = RAIZ / "runs" / "pcb" / "weights" / "best.pt"
    PESOS_POR_DEFECTO.parent.mkdir(exist_ok=True)
    PESOS_POR_DEFECTO.write_bytes(mejor.read_bytes())
    print(f"Modelo guardado en {PESOS_POR_DEFECTO}")


def cmd_evaluar(a):
    from .evaluacion import evaluar, tabla_markdown
    from .inferencia import cargar_modelo

    modelo = None if a.solo_plantilla else cargar_modelo(a.pesos)
    r = evaluar(Path(a.deeppcb) / "PCBData", modelo, a.confianza)
    tabla = tabla_markdown(r)
    print(tabla)
    if a.guardar:
        Path(a.guardar).write_text(tabla + "\n", encoding="utf-8")
        resumen = {k: (v.total.__dict__ | {"f1": v.total.f1} if hasattr(v, "total") else v)
                   for k, v in r.items()}
        Path(a.guardar).with_suffix(".json").write_text(json.dumps(resumen, indent=2))


def cmd_detectar(a):
    from .inferencia import cargar_modelo, procesar_carpeta

    csv = procesar_carpeta(cargar_modelo(a.pesos), Path(a.entrada), Path(a.salida), a.confianza)
    print(f"Informe: {csv}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="detector_pcb", description="Detector de defectos en tarjetas PCB")
    sub = p.add_subparsers(dest="comando", required=True)

    s = sub.add_parser("preparar", help="descarga DeepPCB y crea el dataset YOLO")
    s.add_argument("--deeppcb", default=DIR_DEEPPCB)
    s.add_argument("--salida", default=DIR_YOLO)
    s.set_defaults(func=cmd_preparar)

    s = sub.add_parser("entrenar", help="entrena YOLO")
    s.add_argument("--epocas", type=int, default=100)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--modelo-base", default="yolo11n.pt")
    s.add_argument("--dispositivo", default=None, help="'cpu', '0' para la primera GPU, etc.")
    s.add_argument("--salida-datos", default=DIR_YOLO)
    s.set_defaults(func=cmd_entrenar)

    s = sub.add_parser("evaluar", help="compara YOLO con el método por plantilla")
    s.add_argument("--pesos", default=PESOS_POR_DEFECTO)
    s.add_argument("--deeppcb", default=DIR_DEEPPCB)
    s.add_argument("--confianza", type=float, default=0.5)
    s.add_argument("--solo-plantilla", action="store_true")
    s.add_argument("--guardar", help="ruta .md donde guardar la tabla de resultados")
    s.set_defaults(func=cmd_evaluar)

    s = sub.add_parser("detectar", help="analiza una carpeta de imágenes")
    s.add_argument("entrada")
    s.add_argument("--pesos", default=PESOS_POR_DEFECTO)
    s.add_argument("-o", "--salida", default="resultados")
    s.add_argument("--confianza", type=float, default=0.5)
    s.set_defaults(func=cmd_detectar)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
