"""cross-memory package."""

import os
import sys
from pathlib import Path

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    for _dll_dir in (Path(sys.executable).parent, Path(sys.prefix), Path(sys.prefix) / "Scripts"):
        if _dll_dir.is_dir():
            os.add_dll_directory(str(_dll_dir))

__version__ = "0.1.0"
