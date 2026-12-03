"""Configuration, hardware/CUDA detection, and diagnostic utilities."""

from __future__ import annotations

import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

try:
    import truststore  # type: ignore

    truststore.inject_into_ssl()
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

logger = logging.getLogger("smart_traffic_ai")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def resolve_path(path_value: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve relative paths against the project root."""
    p = Path(path_value)
    return p if p.is_absolute() else (base_dir / p)


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration with safe defaults."""
    path = resolve_path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def save_config(config: dict[str, Any], config_path: str | Path = DEFAULT_CONFIG_PATH) -> Path:
    """Persist configuration dictionary back to YAML."""
    path = resolve_path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False, allow_unicode=True)
    return path


def resolve_device(requested: str = "auto") -> tuple[str, str | None]:
    """Return (device_string, warning_or_none) with automatic CUDA fallback to CPU."""
    req = (requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu", None

    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            if req in ("auto", "cuda", "cuda:0", "0"):
                return "cuda:0", None
            return req, None
        warning = "CUDA is not available in this PyTorch environment; falling back to CPU."
        return "cpu", warning
    except Exception as exc:
        warning = f"PyTorch unavailable or failed CUDA probe ({exc}); falling back to CPU."
        return "cpu", warning


def get_process_memory_mb() -> float | None:
    """Return current process RSS memory in MB if psutil is installed."""
    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return None


def collect_diagnostics(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Collect Python, GPU/CUDA, OpenCV, Ultralytics, OCR, GUI and weight status."""
    diag: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "os": f"{platform.system()} {platform.release()}",
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "opencv_version": None,
        "ultralytics_version": None,
        "paddleocr_available": False,
        "streamlit_available": False,
        "reportlab_available": False,
        "tkinter_available": False,
        "process_ram_mb": get_process_memory_mb(),
        "models": {},
        "warnings": [],
    }

    try:
        import torch  # type: ignore

        diag["torch_version"] = getattr(torch, "__version__", "unknown")
        diag["cuda_available"] = bool(torch.cuda.is_available())
        if diag["cuda_available"]:
            diag["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            diag["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        else:
            diag["warnings"].append("PyTorch installed without active CUDA; inference will run on CPU.")
    except Exception as exc:
        diag["warnings"].append(f"PyTorch not installed or unusable: {exc}")

    for mod_name, field in [
        ("cv2", "opencv_version"),
        ("ultralytics", "ultralytics_version"),
    ]:
        try:
            mod = __import__(mod_name)
            diag[field] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            diag["warnings"].append(f"{mod_name} unavailable: {exc}")

    for mod_name, flag in [
        ("paddleocr", "paddleocr_available"),
        ("streamlit", "streamlit_available"),
        ("reportlab", "reportlab_available"),
        ("tkinter", "tkinter_available"),
    ]:
        try:
            __import__(mod_name)
            diag[flag] = True
        except Exception:
            diag[flag] = False

    try:
        cfg = load_config(config_path)
        models_cfg = cfg.get("models", {})
        for key in ("vehicle", "helmet", "plate"):
            rel = models_cfg.get(key)
            if not rel:
                diag["models"][key] = {"configured": None, "exists": False}
                continue
            full = resolve_path(rel)
            diag["models"][key] = {
                "configured": str(rel),
                "resolved": str(full),
                "exists": full.exists(),
                "size_mb": round(full.stat().st_size / (1024**2), 2) if full.exists() else 0.0,
            }
            if not full.exists():
                diag["warnings"].append(f"Model weight missing for '{key}': {rel}")
    except Exception as exc:
        diag["warnings"].append(f"Failed reading config.yaml: {exc}")

    return diag
