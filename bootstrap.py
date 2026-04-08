from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"


def pick_python() -> str:
    py_launcher = shutil.which("py")
    if py_launcher:
        probe = subprocess.run(["py", "-3.11", "-c", "import sys;print(sys.executable)"], capture_output=True, text=True)
        if probe.returncode == 0:
            return "py -3.11"
    return sys.executable


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def ensure_venv() -> None:
    if VENV_DIR.exists():
        py = venv_python()
        if py.exists():
            probe = subprocess.run([str(py), "-c", "import sys;print(sys.version_info[:2])"], capture_output=True, text=True)
            if "(3, 11)" in probe.stdout:
                return
        shutil.rmtree(VENV_DIR, ignore_errors=True)

    selected = pick_python()
    if selected == "py -3.11":
        run(["py", "-3.11", "-m", "venv", str(VENV_DIR)])
    else:
        run([selected, "-m", "venv", str(VENV_DIR)])


def ensure_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if not missing:
        return
    print("[warn] Missing tools:", ", ".join(missing))
    print("[warn] Install FFmpeg and ensure ffmpeg/ffprobe are in PATH.")
    if os.name == "nt":
        print("[hint] Windows: winget install Gyan.FFmpeg")
    else:
        print("[hint] Ubuntu/Debian: sudo apt-get install -y ffmpeg")


def main() -> None:
    print("[info] Preferred Python: 3.11")
    ensure_venv()
    py = str(venv_python())

    run([py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([py, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])

    ensure_ffmpeg()

    print("\n[ok] Setup complete.")
    print("[next] Run CLI:")
    if os.name == "nt":
        print("  .venv\\Scripts\\python.exe main.py --input video.mp4 --model lama")
    else:
        print("  .venv/bin/python main.py --input video.mp4 --model lama")


if __name__ == "__main__":
    main()
