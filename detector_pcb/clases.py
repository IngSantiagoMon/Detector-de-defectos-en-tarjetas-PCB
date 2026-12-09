"""Tipos de defecto del dataset DeepPCB.

DeepPCB numera los defectos del 1 al 6 (0 es fondo y no se usa).
YOLO necesita índices desde 0, así que restamos 1 al convertir.
"""

# id YOLO -> (nombre corto en inglés, nombre en español)
CLASES = {
    0: ("open", "circuito abierto"),
    1: ("short", "cortocircuito"),
    2: ("mousebite", "mordida de ratón"),
    3: ("spur", "espuela"),
    4: ("copper", "cobre espurio"),
    5: ("pin-hole", "poro"),
}

NOMBRES_EN = [CLASES[i][0] for i in range(len(CLASES))]
NOMBRES_ES = [CLASES[i][1] for i in range(len(CLASES))]


def id_deeppcb_a_yolo(tipo: int) -> int:
    """Convierte el tipo de DeepPCB (1..6) al índice de YOLO (0..5)."""
    if not 1 <= tipo <= 6:
        raise ValueError(f"Tipo de defecto fuera de rango (1..6): {tipo}")
    return tipo - 1
