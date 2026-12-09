"""Permite ejecutar pytest desde cualquier carpeta.

Agrega la raíz del proyecto al path para que `import detector_pcb` funcione
aunque pytest se lance desde otra ubicación.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
