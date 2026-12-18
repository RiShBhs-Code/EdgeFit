"""Best-effort host and NVIDIA device information."""

import platform
import shutil
import subprocess
from typing import Any


def detect_device(profile: dict[str, Any] | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu": platform.processor(),
        "ram_bytes": None,
        "gpu_name": None,
        "vram_bytes": None,
    }
    try:
        import os

        if hasattr(os, "sysconf"):
            info["ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            output = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).splitlines()[0]
            name, memory_mib = (part.strip() for part in output.split(",", 1))
            info["gpu_name"] = name
            info["vram_bytes"] = int(float(memory_mib) * 1024 * 1024)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    info["profile"] = profile or {}
    return info
