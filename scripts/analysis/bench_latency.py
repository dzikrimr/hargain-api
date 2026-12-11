"""Ukur latensi inference beberapa checkpoint berturut-turut pada kondisi GPU yang sama.

Pakai:
  python scripts/bench_latency.py --weights a.pt:640 b.pt:960 --data data/dataset_v13/data.yaml
"""

import argparse
import statistics
import time
from pathlib import Path

import torch
from ultralytics import YOLO

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def bench(weights: Path, imgsz: int, images: list[Path], device: str, warmup: int, runs: int) -> dict:
    model = YOLO(str(weights))
    for path in images[:warmup]:
        model.predict(str(path), imgsz=imgsz, device=device, verbose=False)
    if device != "cpu":
        torch.cuda.synchronize()

    timings = []
    for path in images[:runs]:
        start = time.perf_counter()
        result = model.predict(str(path), imgsz=imgsz, device=device, verbose=False)[0]
        if device != "cpu":
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
        speed = result.speed
    timings.sort()
    return {
        "median_ms": statistics.median(timings),
        "p90_ms": timings[int(len(timings) * 0.9) - 1],
        "mean_ms": statistics.fmean(timings),
        "inference_ms": speed["inference"],
        "preprocess_ms": speed["preprocess"],
        "postprocess_ms": speed["postprocess"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark latensi end-to-end per gambar.")
    parser.add_argument("--weights", nargs="+", required=True, help="path.pt:imgsz")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    image_dir = args.data.parent / "images" / "test"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if len(images) < args.runs:
        args.runs = len(images)

    print(f"device={args.device}  warmup={args.warmup}  runs={args.runs}  batch=1")
    print(f"{'model':34}{'imgsz':>7}{'median':>9}{'mean':>9}{'p90':>9}{'infer':>8}{'pre':>7}{'post':>7}")
    for spec in args.weights:
        path, _, size = spec.rpartition(":")
        stats = bench(Path(path), int(size), images, args.device, args.warmup, args.runs)
        label = Path(path).parent.parent.name[:33]
        print(f"{label:34}{size:>7}{stats['median_ms']:>9.2f}{stats['mean_ms']:>9.2f}{stats['p90_ms']:>9.2f}"
              f"{stats['inference_ms']:>8.2f}{stats['preprocess_ms']:>7.2f}{stats['postprocess_ms']:>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
