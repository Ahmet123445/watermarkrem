# Video Watermark Remover

Local-first Python pipeline for removing static corner watermarks from videos you own.

Recommended runtime: Python 3.11

## Features

- Frame-based processing via FFmpeg
- Watermark detection: manual region -> Florence-2 -> fallback corner region
- Inpainting engine: IOPaint (LaMa) via Python API
- ProPainter option is reserved but not yet wired in this build
- Optional batch folder processing
- FastAPI endpoints and Gradio UI

## Quick Start

1. One-command setup:

```bash
python bootstrap.py
```

2. Install FFmpeg and ensure `ffmpeg` + `ffprobe` are in PATH.

3. Run CLI:

```bash
python main.py --input video.mp4

# Detect-only mode
python main.py --input video.mp4 --detect-only
```

## Config

Configuration lives in `config.yaml`.

Environment variable override format:

- Prefix: `WMR__`
- Separator: `__`
- Example: `WMR__INPAINTING__DEVICE=cpu`

## API

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000
```

## UI

```bash
python -m ui.gradio_app
```

## Installation Details

See `INSTALL.md` for full setup and run instructions.
