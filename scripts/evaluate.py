"""Evaluasi best.pt pada split TEST (tidak dipakai saat training maupun pemilihan model).

Contoh:
    python scripts\\evaluate.py --weights runs\\train\\<run>\\weights\\best.pt

Artefak: runs\\evaluate\\<nama>\\ (confusion matrix, kurva PR/F1/P/R, metrics.json, per_class_metrics.csv)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_DATA_YAML, RUNS_DIR, list_images, load_data_yaml, resolve_split_dirs, timestamp, write_json,
)

EVALUATION_SPLIT = "test"
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 4
# conf rendah adalah standar perhitungan mAP; threshold tinggi akan memotong kurva PR.
DEFAULT_CONF = 0.001
DEFAULT_IOU = 0.7
EVALUATE_PROJECT_DIR = RUNS_DIR / "evaluate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi model YOLOv11 pada test set.")
    parser.add_argument("--weights", type=Path, required=True, help="Path best.pt")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", help="Nama folder hasil (default: test_<timestamp>)")
    return parser.parse_args()


def precheck(args: argparse.Namespace) -> str | None:
    if not args.weights.is_file():
        return f"Bobot tidak ditemukan: {args.weights}"
    try:
        config = load_data_yaml(args.data)
    except (FileNotFoundError, ValueError) as error:
        return str(error)
    test_dir = resolve_split_dirs(config, args.data).get(EVALUATION_SPLIT)
    if test_dir is None:
        return "data.yaml tidak mendefinisikan split 'test'."
    if not test_dir.is_dir() or not list_images(test_dir):
        return f"Test set kosong atau tidak ada: {test_dir}"
    return None


def per_class_rows(metrics) -> list[dict]:
    rows = []
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, map50, map50_95 = metrics.box.class_result(index)
        rows.append({"class_id": int(class_id), "class_name": metrics.names[int(class_id)],
                     "precision": round(float(precision), 4), "recall": round(float(recall), 4),
                     "mAP50": round(float(map50), 4), "mAP50-95": round(float(map50_95), 4)})
    return rows


def save_results(save_dir: Path, overall: dict, rows: list[dict], metrics, args: argparse.Namespace) -> None:
    write_json(save_dir / "metrics.json", {"split": EVALUATION_SPLIT, "weights": str(args.weights),
                                           "data": str(args.data), "overall": overall, "per_class": rows,
                                           "speed_ms_per_image": metrics.speed})
    with (save_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["class_id", "class_name", "precision", "recall", "mAP50", "mAP50-95"])
        writer.writeheader()
        writer.writerows(rows)
    matrix = metrics.confusion_matrix.matrix
    labels = [metrics.names[index] for index in range(len(metrics.names))] + ["background"]
    with (save_dir / "confusion_matrix_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["predicted \\ true", *labels])
        writer.writerows([labels[row], *map(int, matrix[row])] for row in range(len(labels)))


def print_results(overall: dict, rows: list[dict], save_dir: Path) -> None:
    print("\n=== Hasil evaluasi TEST SET ===")
    for key, value in overall.items():
        print(f"{key:<10}: {value:.4f}")
    print(f"\n{'kelas':<22}{'P':>8}{'R':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for row in rows:
        print(f"{row['class_name']:<22}{row['precision']:>8.4f}{row['recall']:>8.4f}{row['mAP50']:>8.4f}{row['mAP50-95']:>10.4f}")
    print(f"\nArtefak evaluasi (confusion_matrix*.png, kurva PR/F1/P/R, metrics.json, CSV): {save_dir}")
    for artifact in sorted(save_dir.iterdir()):
        print(f"  - {artifact.name}")


def main() -> int:
    args = parse_args()
    args.weights, args.data = args.weights.resolve(), args.data.resolve()
    problem = precheck(args)
    if problem:
        print(f"EVALUASI DIBATALKAN: {problem}")
        return 2

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    validator_dirs: list[Path] = []
    # DetMetrics tidak menyimpan save_dir di Ultralytics 8.3, jadi diambil dari validator.
    model.add_callback("on_val_end", lambda validator: validator_dirs.append(Path(validator.save_dir)))
    metrics = model.val(data=str(args.data), split=EVALUATION_SPLIT, imgsz=args.imgsz, batch=args.batch,
                        conf=args.conf, iou=args.iou, device=args.device, plots=True, save_json=False,
                        project=str(EVALUATE_PROJECT_DIR), name=args.name or f"test_{timestamp()}", exist_ok=False)
    if len(metrics.box.ap_class_index) == 0:
        print("Tidak ada metrik yang dihasilkan (tidak ada label/prediksi yang cocok di test set). Tidak ada angka yang dilaporkan.")
        return 1
    overall = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
               "mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}
    rows = per_class_rows(metrics)
    save_dir = validator_dirs[-1]
    save_results(save_dir, overall, rows, metrics, args)
    print_results(overall, rows, save_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
