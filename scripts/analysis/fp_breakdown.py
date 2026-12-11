"""Pecah false positive per kategori untuk satu checkpoint pada split test.

Kategori FP (match IoU 0.5, urut dari confidence tertinggi):
  dup      : menumpuk di GT yang sudah dipakai prediksi lain
  wrongcls : IoU >= 0.5 ke GT kelas lain
  partial  : IoU 0.1-0.5 ke GT mana pun (box kena objek tapi meleset)
  none     : tidak menyentuh GT sama sekali

Pakai:
  python scripts/fp_breakdown.py --weights <best.pt> --data <data.yaml> [--imgsz 640] [--iou 0.7] [--conf 0.25]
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


def load_ground_truth(image_path: Path, width: int, height: int) -> np.ndarray:
    label_path = Path(str(image_path).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))
    label_path = label_path.with_suffix(".txt")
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
    parser = argparse.ArgumentParser(description="Bedah false positive per kategori.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="data.yaml; split test dipakai")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7, help="IoU NMS")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    image_dir = args.data.parent / "images" / "test"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        print(f"Tidak ada gambar test di {image_dir}")
        return 2

    model = YOLO(str(args.weights))
    names = model.names
    stats = collections.defaultdict(collections.Counter)

    # Satu gambar per panggilan: batch penuh pada imgsz besar menghabiskan VRAM 4 GB.
    for image_path in images:
        result = model.predict(str(image_path), conf=args.conf, iou=args.iou,
                               imgsz=args.imgsz, device=args.device, verbose=False)[0]
        height, width = result.orig_shape
        gt = load_ground_truth(image_path, width, height)
        gt_boxes, gt_cls = gt[:, 1:], gt[:, 0].astype(int)

        pred_boxes = result.boxes.xyxy.cpu().numpy()
        pred_cls = result.boxes.cls.cpu().numpy().astype(int)
        order = np.argsort(-result.boxes.conf.cpu().numpy())
        pred_boxes, pred_cls = pred_boxes[order], pred_cls[order]

        overlaps = iou_matrix(pred_boxes, gt_boxes)
        matched: set[int] = set()
        for i in range(len(pred_boxes)):
            key = names[pred_cls[i]]
            same = np.where(gt_cls == pred_cls[i])[0]
            best, best_idx = max(((overlaps[i, j], j) for j in same), default=(-1.0, -1))
            if best >= 0.5 and best_idx not in matched:
                matched.add(best_idx)
                stats[key]["TP"] += 1
                continue
            if best >= 0.5:
                stats[key]["FP_dup"] += 1
                continue
            other = np.where(gt_cls != pred_cls[i])[0]
            best_other = max((overlaps[i, j] for j in other), default=0.0)
            if best_other >= 0.5:
                stats[key]["FP_wrongcls"] += 1
            elif best >= 0.1 or best_other >= 0.1:
                stats[key]["FP_partial"] += 1
            else:
                stats[key]["FP_none"] += 1
        for j in range(len(gt_boxes)):
            if j not in matched:
                stats[names[gt_cls[j]]]["FN"] += 1

    print(f"weights={args.weights}  imgsz={args.imgsz}  conf={args.conf}  nms_iou={args.iou}  images={len(images)}")
    header = f"{'class':24}{'TP':>6}{'FN':>6}{'FPdup':>7}{'FPwrong':>8}{'FPpartial':>10}{'FPnone':>8}{'P':>7}{'R':>7}{'part/TP':>9}"
    print(header)
    for i in range(len(names)):
        key = names[i]
        c = stats[key]
        fp = c["FP_dup"] + c["FP_wrongcls"] + c["FP_partial"] + c["FP_none"]
        precision = c["TP"] / max(c["TP"] + fp, 1)
        recall = c["TP"] / max(c["TP"] + c["FN"], 1)
        ratio = c["FP_partial"] / max(c["TP"], 1)
        print(f"{key:24}{c['TP']:>6}{c['FN']:>6}{c['FP_dup']:>7}{c['FP_wrongcls']:>8}"
              f"{c['FP_partial']:>10}{c['FP_none']:>8}{precision:>7.3f}{recall:>7.3f}{ratio:>9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
