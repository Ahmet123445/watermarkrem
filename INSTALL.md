# Installation Guide

## One-command setup

After cloning the repository, run:

```bash
python bootstrap.py
```

Python 3.11 is recommended and used automatically when available.

This will:

- Create a local virtual environment in `.venv`
- Upgrade pip/setuptools/wheel
- Install all Python dependencies from `requirements.txt`
- Check whether `ffmpeg` and `ffprobe` are available

## Run the app

### CLI

Windows:

```bash
.venv\Scripts\python.exe main.py --input video.mp4 --model lama
```

Linux/macOS:

```bash
.venv/bin/python main.py --input video.mp4 --model lama
```

### API

```bash
.venv\Scripts\python.exe -m uvicorn api.server:app --host 0.0.0.0 --port 8000
```

### Gradio UI

```bash
.venv\Scripts\python.exe -m ui.gradio_app
```

## FFmpeg requirement

You must have FFmpeg installed and available in PATH.

- Windows example: `winget install Gyan.FFmpeg`
- Ubuntu/Debian example: `sudo apt-get install -y ffmpeg`
