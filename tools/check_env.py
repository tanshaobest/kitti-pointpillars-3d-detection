"""Print the basic Python environment for this project.

This is intentionally dependency-light: it should run before NumPy, PyTorch
or any other package is installed.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform
import sys


PACKAGES = ("numpy", "matplotlib", "torch", "pandas", "yaml")


def package_status(name: str) -> str:
    if importlib.util.find_spec(name) is None:
        return "not installed"
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - diagnostics only
        return f"import error: {exc}"
    return str(getattr(module, "__version__", "installed"))


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Platform: {platform.platform()}")
    for name in PACKAGES:
        print(f"{name}: {package_status(name)}")

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        except Exception as exc:  # pragma: no cover - diagnostics only
            print(f"torch.cuda.is_available(): check failed: {exc}")
    else:
        print("torch.cuda.is_available(): unavailable (torch not installed)")


if __name__ == "__main__":
    main()
