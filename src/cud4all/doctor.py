import json
import platform
import shutil
import subprocess

def run_command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=15, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None

def inventory():
    system = platform.system()
    wsl = system == "Linux" and "microsoft" in platform.release().lower()
    devices = []
    status = "unavailable"
    if system == "Windows":
        raw = run_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop'; Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json -Compress"])
        if raw:
            try:
                rows = json.loads(raw)
                if isinstance(rows, dict):
                    rows = [rows]
                devices = [{"name": r.get("Name"), "driver": r.get("DriverVersion")} for r in rows]
                status = "enumerated"
            except (ValueError, TypeError, AttributeError):
                status = "parse_failed"
    elif system == "Linux" and not wsl and shutil.which("lspci"):
        raw = run_command(["lspci", "-mm"])
        if raw is not None:
            devices = [{"description": line} for line in raw.splitlines() if any(x in line.lower() for x in ('vga compatible controller', '3d controller', 'display controller'))]
            status = "enumerated"
    return {"os": system, "architecture": platform.machine(), "wsl": wsl, "gpu_inventory_status": status, "gpus": devices, "tools_on_path": {name: bool(shutil.which(name)) for name in ("hipcc", "rocminfo", "vulkaninfo", "clinfo")}, "gpu_compute": "not_tested", "cuda_compatibility": "not_tested"}
