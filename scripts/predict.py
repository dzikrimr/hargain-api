"""Deteksi komoditas bahan pangan pada satu gambar atau folder gambar.

Contoh:
    python scripts\\predict.py --weights runs\\train\\<run>\\weights\\best.pt --source foto_pasar.jpg
    python scripts\\predict.py --weights runs\\train\\<run>\\weights\\best.pt --source folder_foto --conf 0.4

Tujuannya mengenali keberadaan komoditas, bukan menghitung jumlah atau memperkirakan berat.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import IMAGE_EXTENSIONS, RUNS_DIR, list_images, timestamp, write_json  # noqa: E402

DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 640
PREDICT_PROJECT_DIR = RUNS_DIR / "predict"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediksi YOLOv11 bahan pangan.")
    parser.add_argument("--weights", type=Path, required=True, help="Path best.pt")
    parser.add_argument("--source", type=Path, required=True, help="File gambar atau folder gambar")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Confidence threshold (0-1)")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--device", default="0", help="'0' untuk GPU, 'cpu' untuk CPU")
    parser.add_argument("--output", type=Path, default=PREDICT_PROJECT_DIR, help="Folder induk hasil prediksi")
    parser.add_argument("--name", help="Nama subfolder hasil (default: predict_<timestamp>)")
    return parser.parse_args()


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source] if source.suffix.lower() in IMAGE_EXTENSIONS else []
    return list_images(source) if source.is_dir() else []


def validate(args: argparse.Namespace) -> tuple[list[Path], str | None]:
    if not args.weights.is_file():
        return [], f"Model tidak ditemukan: {args.weights}"
    if not 0 <= args.conf <= 1:
        return [], f"--conf harus di antara 0 dan 1, diberikan {args.conf}"
    if not args.source.exists():
        return [], f"Gambar/folder tidak ditemukan: {args.source}"
    images = collect_images(args.source)
    if not images:
        return [], f"Tidak ada file gambar ({', '.join(sorted(IMAGE_EXTENSIONS))}) di: {args.source}"
    return images, None


def describe_result(result) -> dict:
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = (round(value, 1) for value in box.xyxy[0].tolist())
        detections.append({"class_id": class_id, "class_name": result.names[class_id],
                           "confidence": round(float(box.conf.item()), 4), "bbox_xyxy": [x1, y1, x2, y2]})
    present = sorted({detection["class_name"] for detection in detections})
    return {"image": result.path, "commodities_present": present, "detections": detections}


def print_result(summary: dict) -> None:
    print(f"\n{summary['image']}")
    if not summary["detections"]:
        print("  (tidak ada komoditas terdeteksi di atas threshold)")
        return
    print(f"  Komoditas terdeteksi: {', '.join(summary['commodities_present'])}")
    for detection in summary["detections"]:
        print(f"    {detection['class_name']:<22} conf={detection['confidence']:.2f} bbox(x1,y1,x2,y2)={detection['bbox_xyxy']}")


def main() -> int:
    args = parse_args()
    args.weights, args.source = args.weights.resolve(), args.source.resolve()
    images, problem = validate(args)
    if problem:
        print(f"PREDIKSI DIBATALKAN: {problem}")
        return 2

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    name = args.name or f"predict_{timestamp()}"
    summaries = []
    for image in images:
        for result in model.predict(source=str(image), conf=args.conf, imgsz=args.imgsz, device=args.device,
                                    save=True, project=str(args.output.resolve()), name=name, exist_ok=True, verbose=False):
            summary = describe_result(result)
            summaries.append(summary)
            print_result(summary)
            save_dir = Path(result.save_dir)
    write_json(save_dir / "predictions.json", {"weights": str(args.weights), "conf": args.conf, "results": summaries})
    print(f"\nGambar hasil + predictions.json: {save_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
