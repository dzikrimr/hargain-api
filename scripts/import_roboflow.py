"""Impor ekspor Roboflow YOLOv11 ke data/annotated dengan pemetaan ulang ID kelas.

Contoh:
    python scripts\\import_roboflow.py --dry-run
    python scripts\\import_roboflow.py
    python scripts\\import_roboflow.py --only garlic

Aturan:
  - Sumber hanya dibaca; file disalin ke <output_dir>/<name>/{images,labels}/.
  - Setiap nama kelas sumber WAJIB ada di class_map; kelas tak terpetakan membatalkan impor.
  - Polygon segmentasi dikonversi ke bbox (min/max titik), sama seperti segments2boxes Ultralytics.
  - Split asli Roboflow dicatat di nama file (train__/valid__/test__) dan manifest, lalu dibagi ulang
    oleh split_dataset.py agar seluruh sumber memakai rasio 70/20/10 yang sama.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    EXPECTED_CLASSES, IMAGE_EXTENSIONS, PROJECT_ROOT, YOLO_FIELDS_PER_LINE, class_names_from_config,
    load_data_yaml, write_json,
)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "roboflow_import.yaml"
ROBOFLOW_SPLITS = ("train", "valid", "test")
MIN_POLYGON_FIELDS = 7  # class + minimal 3 titik (x, y)


@dataclass
class SourceResult:
    name: str
    images_imported: int = 0
    polygons_converted: int = 0
    excluded: Counter = field(default_factory=Counter)
    objects_per_class: Counter = field(default_factory=Counter)
    manifest: list[list[str]] = field(default_factory=list)


def polygon_to_bbox(values: list[float]) -> tuple[float, float, float, float]:
    xs = [min(max(x, 0.0), 1.0) for x in values[0::2]]
    ys = [min(max(y, 0.0), 1.0) for y in values[1::2]]
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    return (x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min


def build_id_map(source: dict) -> dict[int, int | None]:
    """ID kelas sumber -> ID penelitian (None = keluarkan gambar)."""
    source_names = class_names_from_config(load_data_yaml(Path(source["path"]) / "data.yaml"))
    class_map = {str(key): value for key, value in source["class_map"].items()}
    unmapped = [name for name in source_names if str(name) not in class_map]
    if unmapped:
        raise ValueError(f"[{source['name']}] kelas sumber belum dipetakan di config: {unmapped}")
    invalid = [value for value in class_map.values() if value is not None and value not in EXPECTED_CLASSES]
    if invalid:
        raise ValueError(f"[{source['name']}] nama kelas tujuan tidak dikenal: {invalid}")
    return {index: (EXPECTED_CLASSES.index(class_map[str(name)]) if class_map[str(name)] else None)
            for index, name in enumerate(source_names)}


def convert_label(label_path: Path, id_map: dict[int, int | None]) -> tuple[list[str] | None, int, str]:
    """Kembalikan (baris baru | None jika gambar dikeluarkan, jumlah polygon dikonversi, alasan)."""
    lines, polygons = [], 0
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        tokens = raw.split()
        if not tokens:
            continue
        source_id = int(float(tokens[0]))
        if source_id not in id_map:
            return None, 0, f"id_sumber_tidak_dikenal_{source_id}"
        if id_map[source_id] is None:
            return None, 0, "memuat_kelas_dikeluarkan"
        values = [float(token) for token in tokens[1:]]
        if len(tokens) == YOLO_FIELDS_PER_LINE:
            box = tuple(values)
        elif len(tokens) >= MIN_POLYGON_FIELDS and len(values) % 2 == 0:
            box, polygons = polygon_to_bbox(values), polygons + 1
        else:
            return None, 0, f"format_baris_tidak_valid_{len(tokens)}_kolom"
        lines.append(f"{id_map[source_id]} " + " ".join(f"{value:.6f}" for value in box))
    return lines, polygons, ""


def import_split(source: dict, split: str, id_map: dict, target: Path, result: SourceResult, dry_run: bool) -> None:
    image_dir = Path(source["path"]) / split / "images"
    label_dir = Path(source["path"]) / split / "labels"
    for image in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            result.excluded["tanpa_label"] += 1
            continue
        lines, polygons, reason = convert_label(label, id_map)
        if lines is None:
            result.excluded[reason] += 1
            continue
        if not lines:
            result.excluded["label_kosong"] += 1
            continue
        output_stem = f"{split}__{image.stem}"
        if not dry_run:
            shutil.copy2(image, target / "images" / f"{output_stem}{image.suffix.lower()}")
            (target / "labels" / f"{output_stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        result.images_imported += 1
        result.polygons_converted += polygons
        result.objects_per_class.update(EXPECTED_CLASSES[int(line.split()[0])] for line in lines)
        result.manifest.append([split, str(image), str(label), output_stem])


def import_source(source: dict, output_dir: Path, dry_run: bool) -> SourceResult:
    target = output_dir / source["name"]
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} sudah berisi data hasil impor. Tidak ditimpa; hapus manual jika ingin impor ulang.")
    id_map = build_id_map(source)
    result = SourceResult(source["name"])
    if not dry_run:
        (target / "images").mkdir(parents=True)
        (target / "labels").mkdir(parents=True)
    for split in ROBOFLOW_SPLITS:
        if (Path(source["path"]) / split / "images").is_dir():
            import_split(source, split, id_map, target, result, dry_run)
    if not dry_run:
        write_report(target, source, result)
    return result


def write_report(target: Path, source: dict, result: SourceResult) -> None:
    with (target / "import_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([["roboflow_split", "source_image", "source_label", "output_stem"], *result.manifest])
    write_json(target / "import_report.json", {
        "source_path": source["path"], "class_map": source["class_map"], "images_imported": result.images_imported,
        "polygons_converted_to_bbox": result.polygons_converted, "excluded": dict(result.excluded),
        "objects_per_class": dict(result.objects_per_class),
    })


def print_result(result: SourceResult, dry_run: bool) -> None:
    verb = "akan diimpor" if dry_run else "diimpor"
    print(f"[{result.name}] {result.images_imported} gambar {verb} | polygon->bbox: {result.polygons_converted} | "
          f"dikeluarkan: {dict(result.excluded) or '-'} | objek: {dict(result.objects_per_class)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Impor dataset Roboflow dengan pemetaan kelas eksplisit.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", action="append", help="Hanya impor sumber dengan nama ini (boleh diulang)")
    parser.add_argument("--dry-run", action="store_true", help="Hitung saja tanpa menyalin")
    args = parser.parse_args()

    config = load_data_yaml(args.config)
    output_dir = (PROJECT_ROOT / config["output_dir"]).resolve()
    sources = [source for source in config["sources"] if source.get("enabled") and (not args.only or source["name"] in args.only)]
    skipped = [source["name"] for source in config["sources"] if not source.get("enabled")]
    if skipped:
        print(f"Dilewati (enabled: false): {', '.join(skipped)}")
    try:
        for source in sources:
            build_id_map(source)
        for source in sources:
            print_result(import_source(source, output_dir, args.dry_run), args.dry_run)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        print(f"IMPOR DIBATALKAN: {error}")
        return 2
    print(f"\nTujuan: {output_dir}" + (" (dry-run, tidak ada file disalin)" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
