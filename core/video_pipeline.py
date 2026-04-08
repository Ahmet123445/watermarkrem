from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


class VideoPipeline:
    def __init__(self) -> None:
        self._check_binaries()

    def _check_binaries(self) -> None:
        for tool in ("ffmpeg", "ffprobe"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"{tool} not found in PATH")

    def probe(self, input_video: str | Path) -> dict[str, Any]:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(input_video),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(proc.stdout)
        video_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
        if not video_stream:
            raise RuntimeError("No video stream found")
        data["_video_stream"] = video_stream
        return data

    def extract_frames(self, input_video: str | Path, frames_dir: str | Path) -> list[Path]:
        frames_dir = Path(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        pattern = frames_dir / "frame_%08d.png"

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            str(pattern),
        ]
        subprocess.run(cmd, check=True)
        return sorted(frames_dir.glob("frame_*.png"))

    def sample_probe_frames(self, input_video: str | Path, out_dir: str | Path, n: int) -> list[Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pattern = out_dir / "frame_%08d.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-frames:v",
            str(n),
            str(pattern),
        ]
        subprocess.run(cmd, check=True)
        return sorted(out_dir.glob("frame_*.png"))

    def _frame_rate_str(self, stream: dict[str, Any]) -> str:
        rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
        if rate == "0/0":
            return "30/1"
        return rate

    def _choose_video_encoder(self, stream: dict[str, Any]) -> str:
        codec = (stream.get("codec_name") or "").lower()
        if codec in {"hevc", "h265"}:
            return "libx265"
        if codec in {"vp9"}:
            return "libvpx-vp9"
        if codec in {"av1"}:
            return "libsvtav1"
        return "libx264"

    def reassemble_video(
        self,
        processed_frames_dir: str | Path,
        input_video: str | Path,
        output_video: str | Path,
        metadata: dict[str, Any],
        preserve_audio: bool = True,
    ) -> Path:
        stream = metadata["_video_stream"]
        fps = self._frame_rate_str(stream)
        encoder = self._choose_video_encoder(stream)
        frame_pattern = Path(processed_frames_dir) / "frame_%08d.png"

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            fps,
            "-start_number",
            "1",
            "-i",
            str(frame_pattern),
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
        ]
        if preserve_audio:
            cmd.extend(["-map", "1:a?"])
        cmd.extend(["-c:v", encoder, "-pix_fmt", "yuv420p"])
        if preserve_audio:
            cmd.extend(["-c:a", "copy"])
        cmd.extend(["-shortest", "-movflags", "+faststart", str(output_video)])

        subprocess.run(cmd, check=True)
        return Path(output_video)
