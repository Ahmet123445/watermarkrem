from __future__ import annotations

import argparse
from pathlib import Path

from core.batch_processor import BatchProcessor
from core.config import load_config
from core.service import WatermarkRemovalService


def parse_region(region_str: str | None) -> list[int] | None:
    if not region_str:
        return None
    parts = [p.strip() for p in region_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--region must be x,y,w,h")
    return [int(v) for v in parts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Video watermark removal pipeline")
    parser.add_argument("--input", required=True, help="Input video file or folder")
    parser.add_argument("--output", default=None, help="Output file path or folder")
    parser.add_argument("--region", default=None, help="Manual region x,y,w,h")
    parser.add_argument("--model", default=None, choices=["lama", "propainter"], help="Inpainting model")
    parser.add_argument("--detect-only", action="store_true", help="Only detect watermark bbox and exit")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    overrides = {}
    if args.model:
        overrides = {"inpainting": {"model": args.model}}

    cfg = load_config(args.config, overrides=overrides)
    service = WatermarkRemovalService(cfg)
    region = parse_region(args.region)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    if args.detect_only:
        det = service.detect_only(input_path, manual_region=region)
        print(f"bbox={det.bbox} source={det.source} confidence={det.confidence:.2f}")
        return

    if input_path.is_dir():
        output_dir = Path(args.output or "./cleaned")
        processor = BatchProcessor(service)
        results = processor.process_folder(input_path, output_dir, manual_region=region)
        ok = sum(1 for r in results if r.ok)
        fail = len(results) - ok
        print(f"batch done: ok={ok} fail={fail}")
        for item in results:
            if item.ok:
                print(f"[OK] {item.input_path} -> {item.output_path}")
            else:
                print(f"[FAIL] {item.input_path}: {item.error}")
        return

    output_path = Path(args.output) if args.output else None

    def progress_cb(progress: float, message: str) -> None:
        print(f"{int(progress * 100):3d}% {message}")

    out = service.process_video(input_path, output_path, manual_region=region, progress_cb=progress_cb)
    print(f"output: {out}")


if __name__ == "__main__":
    main()
