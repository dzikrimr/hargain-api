"""Lacak nasib GT yang tidak cocok (FN): jadi kelas lain, kena box meleset, atau tak tersentuh.

Untuk tiap GT kelas target yang tidak dapat prediksi sekelas dengan IoU >= 0.5:
  wrong_class : ada prediksi kelas lain dengan IoU >= 0.5   -> masalah klasifikasi
  partial     : ada prediksi sekelas dengan IoU 0.1-0.5     -> masalah lokalisasi
  partial_oth : ada prediksi kelas lain dengan IoU 0.1-0.5
  no_box      : tidak ada prediksi apa pun dengan IoU >= 0.1 -> benar-benar terlewat

Pakai:
  python scripts/fn_destination.py --weights a.pt --data data/holdout_cabai/data.yaml --conf 0.05
"""

import argparse
import collections
import os
from pathlib import Path

import numpy as np
from ultralytics import YOLO

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def load_gt(image_path: Path, width: int, height: int) -> np.ndarray:
    label_path = Path(str(image_path).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt")
    rows = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:5])
            rows.append([cls, (x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height])
    return np.array(rows, dtype=float).reshape(-1, 5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Lacak nasib GT yang menjadi FN.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    images = sorted(p for p in (args.data.parent / "images" / "test").iterdir() if p.suffix.lower() in IMAGE_EXT)
    model = YOLO(str(args.weights))
    names = model.names
    fate = collections.defaultdict(collections.Counter)
    stolen_by = collections.defaultdict(collections.Counter)

    for image_path in images:
        result = model.predict(str(image_path), conf=args.conf, iou=args.iou, imgsz=args.imgsz,
                               device=args.device, verbose=False)[0]
        height, width = result.orig_shape
        gt = load_gt(image_path, width, height)
        gt_boxes, gt_cls = gt[:, 1:], gt[:, 0].astype(int)

        boxes = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-result.boxes.conf.cpu().numpy())
        boxes, cls = boxes[order], cls[order]

        overlaps = iou_matrix(boxes, gt_boxes)
        taken: set[int] = set()
        for i in range(len(boxes)):
            same = np.where(gt_cls == cls[i])[0]
            best, best_idx = max(((overlaps[i, j], j) for j in same if j not in taken), default=(0.0, -1))
            if best >= 0.5 and best_idx >= 0:
                taken.add(best_idx)

        for j in range(len(gt_boxes)):
            key = names[gt_cls[j]]
            if j in taken:
                fate[key]["matched"] += 1
                continue
            column = overlaps[:, j] if len(boxes) else np.zeros(0)
            same_pred = np.where(cls == gt_cls[j])[0]
            other_pred = np.where(cls != gt_cls[j])[0]
            best_same = column[same_pred].max() if len(same_pred) else 0.0
            best_other = column[other_pred].max() if len(other_pred) else 0.0
            if best_other >= 0.5:
                fate[key]["wrong_class"] += 1
                stolen_by[key][names[int(cls[other_pred[np.argmax(column[other_pred])]])]] += 1
            elif best_same >= 0.1:
                fate[key]["partial_same"] += 1
            elif best_other >= 0.1:
                fate[key]["partial_other"] += 1
            else:
                fate[key]["no_box"] += 1

    print(f"weights={args.weights.parent.parent.name}  conf={args.conf}  imgsz={args.imgsz}  images={len(images)}")
    print(f"{'kelas':24}{'GT':>6}{'matched':>9}{'wrongcls':>10}{'partSame':>10}{'partOth':>9}{'noBox':>7}")
    for key, counter in fate.items():
        total = sum(counter.values())
        print(f"{key:24}{total:>6}{counter['matched']:>9}{counter['wrong_class']:>10}"
              f"{counter['partial_same']:>10}{counter['partial_other']:>9}{counter['no_box']:>7}")
        if stolen_by[key]:
            print(f"{'  diambil kelas:':24}{dict(stolen_by[key])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
