from __future__ import annotations

from pathlib import Path

import gradio as gr

from core.config import load_config
from core.service import WatermarkRemovalService

CFG = load_config()


def _video_to_path(video_value) -> str:
    if isinstance(video_value, str):
        return video_value
    if isinstance(video_value, dict):
        return str(video_value.get("path") or "")
    return ""


def _parse_region(region_text: str) -> list[int] | None:
    text = (region_text or "").strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Region must be x,y,w,h")
    return [int(v) for v in parts]


def run_remove(video_value, region_text: str, model_name: str) -> str:
    video_path = _video_to_path(video_value)
    if not video_path:
        raise gr.Error("Video is required")
    cfg = load_config(overrides={"inpainting": {"model": model_name}})
    service = WatermarkRemovalService(cfg)
    region = _parse_region(region_text)
    out = service.process_video(Path(video_path), manual_region=region)
    return str(out)


def run_detect(video_value, region_text: str) -> str:
    video_path = _video_to_path(video_value)
    if not video_path:
        raise gr.Error("Video is required")
    service = WatermarkRemovalService(CFG)
    region = _parse_region(region_text)
    det = service.detect_only(Path(video_path), manual_region=region)
    return f"bbox={det.bbox} source={det.source} confidence={det.confidence:.2f}"


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Watermark Remover") as demo:
        gr.Markdown("# Watermark Remover")
        with gr.Row():
            video_input = gr.Video(label="Input Video")
            with gr.Column():
                region_input = gr.Textbox(label="Manual Region", placeholder="x,y,w,h")
                model_input = gr.Dropdown(choices=["lama"], value="lama", label="Inpainting Model")
                detect_btn = gr.Button("Detect")
                run_btn = gr.Button("Remove Watermark")
                detect_out = gr.Textbox(label="Detection")
                output_path = gr.Textbox(label="Output Path")

        detect_btn.click(fn=run_detect, inputs=[video_input, region_input], outputs=[detect_out])
        run_btn.click(fn=run_remove, inputs=[video_input, region_input, model_input], outputs=[output_path])
    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name=CFG.api.host, server_port=7860)
