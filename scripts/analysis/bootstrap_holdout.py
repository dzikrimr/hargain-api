"""Rentang ketidakpastian mAP lewat bootstrap per gambar pada dua checkpoint.

Resample gambar (bukan objek) dengan pengembalian, hitung ulang mAP tiap resample,
lalu laporkan persentil 2.5-97.5 serta berapa sering model A mengungguli model B.

Pakai:
  python scripts/bootstrap_holdout.py --a a.pt --b b.pt --data data/holdout_cabai/data.yaml
"""

import argparse
import collections
import os
from pathlib import Path

import numpy as np
from ultralytics import YOLO

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05)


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


def collect(weights: Path, images: list[Path], imgsz: int, device: str, conf: float, nms_iou: float):
    """Per gambar: daftar (kelas, confidence, iou_terbaik_ke_gt_yang_belum_dipakai) dan jumlah GT per kelas."""
    model = YOLO(str(weights))
    per_image = []
    for image_path in images:
        result = model.predict(str(image_path), conf=conf, iou=nms_iou, imgsz=imgsz, device=device, verbose=False)[0]
        height, width = result.orig_shape
        gt = load_gt(image_path, width, height)
        gt_boxes, gt_cls = gt[:, 1:], gt[:, 0].astype(int)

        boxes = result.boxes.xyxy.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        conf_scores = result.boxes.conf.cpu().numpy()
        order = np.argsort(-conf_scores)
        boxes, cls, conf_scores = boxes[order], cls[order], conf_scores[order]

        overlaps = iou_matrix(boxes, gt_boxes)
        records = []
        for i in range(len(boxes)):
            same = np.where(gt_cls == cls[i])[0]
            best_iou, best_idx = max(((overlaps[i, j], j) for j in same), default=(0.0, -1))
            records.append((int(cls[i]), float(conf_scores[i]), float(best_iou), int(best_idx)))
        per_image.append({"records": records, "gt": collections.Counter(gt_cls.tolist())})
    return per_image


def average_precision(records, n_gt: int) -> float:
    """records: (confidence, cocok_bool) sudah terurut confidence menurun. AP gaya COCO 101 titik."""
    if n_gt == 0:
        return float("nan")
    if not records:
        return 0.0
    matched = np.array([m for _, m in records], dtype=float)
    tp = np.cumsum(matched)
    fp = np.cumsum(1 - matched)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        mask = recall >= r
        ap += (precision[mask].max() if mask.any() else 0.0) / 101
    return ap


def map_for_sample(per_image, indices, class_ids) -> dict:
    """mAP50-95 per kelas pada subset gambar (indeks boleh berulang)."""
    out = {}
    for cls in class_ids:
        aps = []
        for thr in IOU_THRESHOLDS:
            records, n_gt = [], 0
            for k, idx in enumerate(indices):
                item = per_image[idx]
                n_gt += item["gt"].get(cls, 0)
                used = set()
                for c, score, best_iou, best_idx in item["records"]:
                    if c != cls:
                        continue
                    key = (k, best_idx)
                    hit = best_iou >= thr and best_idx >= 0 and key not in used
                    if hit:
                        used.add(key)
                    records.append((score, 1.0 if hit else 0.0))
            records.sort(key=lambda r: -r[0])
            aps.append(average_precision(records, n_gt))
        out[cls] = float(np.nanmean(aps))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap per gambar untuk dua checkpoint.")
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = args.data.parent / "images" / "test"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)

    data_a = collect(args.a, images, args.imgsz, args.device, args.conf, args.nms_iou)
    data_b = collect(args.b, images, args.imgsz, args.device, args.conf, args.nms_iou)

    class_ids = sorted({c for item in data_a for c in item["gt"]})
    names = YOLO(str(args.a)).names
    full = list(range(len(images)))
    base_a, base_b = map_for_sample(data_a, full, class_ids), map_for_sample(data_b, full, class_ids)

    rng = np.random.default_rng(args.seed)
    samples = {cls: {"a": [], "b": []} for cls in class_ids}
    for _ in range(args.resamples):
        idx = rng.integers(0, len(images), len(images))
        res_a, res_b = map_for_sample(data_a, idx, class_ids), map_for_sample(data_b, idx, class_ids)
        for cls in class_ids:
            samples[cls]["a"].append(res_a[cls])
            samples[cls]["b"].append(res_b[cls])

    print(f"gambar={len(images)}  resamples={args.resamples}  metrik=mAP50-95")
    print(f"A = {args.a.parent.parent.name}")
    print(f"B = {args.b.parent.parent.name}\n")
    print(f"{'kelas':24}{'A':>8}{'A 95% CI':>18}{'B':>8}{'B 95% CI':>18}{'selisih':>9}{'P(A>B)':>8}")
    for cls in class_ids:
        arr_a, arr_b = np.array(samples[cls]["a"]), np.array(samples[cls]["b"])
        lo_a, hi_a = np.percentile(arr_a, [2.5, 97.5])
        lo_b, hi_b = np.percentile(arr_b, [2.5, 97.5])
        win = float((arr_a > arr_b).mean())
        print(f"{names[cls]:24}{base_a[cls]:>8.4f}{f'[{lo_a:.4f},{hi_a:.4f}]':>18}"
              f"{base_b[cls]:>8.4f}{f'[{lo_b:.4f},{hi_b:.4f}]':>18}"
              f"{base_a[cls]-base_b[cls]:>+9.4f}{win:>8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
