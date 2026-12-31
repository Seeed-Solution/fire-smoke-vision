"""Test helper to locate vision_base without machine-specific hardcoded paths (B01)."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def ensure_vision_base() -> None:
    """Import vision_base via installed package, PYTHONPATH, or VISION_BASE_PY_PATH."""
    try:
        import vision_base  # noqa: F401
        return
    except ImportError:
        pass
    env_path = os.environ.get("VISION_BASE_PY_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if (p / "vision_base" / "__init__.py").is_file():
            sys.path.insert(0, str(p))
            return
    if Path("/opt/vb/py/vision_base/__init__.py").is_file():
        sys.path.insert(0, "/opt/vb/py")
        return
    raise RuntimeError(
        "vision_base is required for tests: install vision_base or set PYTHONPATH / VISION_BASE_PY_PATH"
    )
