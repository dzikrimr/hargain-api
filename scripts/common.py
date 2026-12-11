"""Utilitas bersama untuk pipeline YOLOv11 bahan pangan."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_DIR = DATA_DIR / "dataset_v18"
DEFAULT_DATA_YAML = DEFAULT_DATASET_DIR / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
REPORTS_DIR = PROJECT_ROOT / "reports"

EXPECTED_CLASSES: tuple[str, ...] = (
    "cabai_merah_besar",
    "cabai_merah_keriting",
    "cabai_rawit_hijau",
    "cabai_rawit_merah",
    "bawang_merah",
    "bawang_putih",
    "daging_sapi",
    "daging_ayam_ras",
    "telur_ayam_ras",
    "gula_pasir",
)
NUM_CLASSES = len(EXPECTED_CLASSES)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
SPLIT_REPORT_FILENAME = "split_report.json"

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
YOLO_FIELDS_PER_LINE = 5
# Toleransi pembulatan dari tool anotasi (mis. 1.0000001) agar tidak dianggap salah.
COORDINATE_TOLERANCE = 1e-6
# Box yang keluar batas lebih kecil dari ini hanya ditandai untuk dicek manual.
OUT_OF_BOUNDS_MANUAL_LIMIT = 0.01
# dHash 8x8 terlalu kasar untuk foto berlatar seragam (foto garlic berbeda berjarak 0-1).
# Pada dHash 16x16 (256 bit), duplikat sungguhan berjarak 0-3 dan foto berbeda >= 5.
DHASH_SIZE = 16
DEFAULT_NEAR_DUPLICATE_DISTANCE = 3


@dataclass(frozen=True)
class BoxAnnotation:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


@dataclass(frozen=True)
class LabelProblem:
    severity: str  # "error" = pasti salah, "warning" = perlu dicek manual
    code: str
    line_number: int
    message: str


@dataclass(frozen=True)
class ParsedLabel:
    boxes: tuple[BoxAnnotation, ...] = ()
    problems: tuple[LabelProblem, ...] = field(default_factory=tuple)

    @property
    def has_errors(self) -> bool:
        return any(problem.severity == "error" for problem in self.problems)

    @property
    def is_empty(self) -> bool:
        return not self.boxes and not self.problems


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_data_yaml(data_yaml: Path) -> dict[str, Any]:
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_yaml}")
    with data_yaml.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Isi data.yaml bukan mapping YAML yang valid: {data_yaml}")
    return config


def class_names_from_config(config: dict[str, Any]) -> list[str]:
    names = config.get("names")
    if isinstance(names, dict):
        return [names[key] for key in sorted(names, key=int)]
    if isinstance(names, list):
        return list(names)
    raise ValueError("Field 'names' di data.yaml tidak ada atau formatnya tidak dikenali.")


def compare_class_names(actual: list[str]) -> list[str]:
    """Kembalikan daftar perbedaan antara kelas di data.yaml dan tabel kelas penelitian."""
    differences = []
    if len(actual) != NUM_CLASSES:
        differences.append(f"Jumlah kelas {len(actual)}, seharusnya {NUM_CLASSES}.")
    for class_id, expected in enumerate(EXPECTED_CLASSES):
        found = actual[class_id] if class_id < len(actual) else None
        if found != expected:
            differences.append(f"ID {class_id}: ditemukan '{found}', seharusnya '{expected}'.")
    return differences


def resolve_split_dirs(config: dict[str, Any], data_yaml: Path) -> dict[str, Path]:
    """Terjemahkan path split di data.yaml menjadi folder gambar absolut."""
    base = Path(config.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    split_dirs = {}
    for split in SPLIT_NAMES:
        value = config.get(split)
        if value:
            split_path = Path(value)
            split_dirs[split] = split_path if split_path.is_absolute() else base / split_path
    return split_dirs


def image_dir_to_label_dir(image_dir: Path) -> Path:
    """Konvensi Ultralytics: ganti komponen 'images' terakhir dengan 'labels'."""
    parts = list(image_dir.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts)
    return image_dir


def list_images(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_candidates(image_path: Path) -> list[Path]:
    """Lokasi label yang didukung: konvensi images/->labels/ dan file .txt di samping gambar."""
    mirrored = image_dir_to_label_dir(image_path.parent) / f"{image_path.stem}.txt"
    beside = image_path.with_suffix(".txt")
    return [mirrored] if mirrored == beside else [mirrored, beside]


def find_label_for_image(image_path: Path) -> Path | None:
    return next((path for path in label_candidates(image_path) if path.is_file()), None)


def _parse_line(tokens: list[str], line_number: int) -> tuple[BoxAnnotation | None, list[LabelProblem]]:
    if len(tokens) != YOLO_FIELDS_PER_LINE:
        detail = "kemungkinan format segmentasi/polygon" if len(tokens) > YOLO_FIELDS_PER_LINE else "kolom kurang"
        return None, [LabelProblem("error", "wrong_field_count", line_number,
                                   f"Ada {len(tokens)} kolom, seharusnya 5 ({detail}).")]
    try:
        class_value = float(tokens[0])
        x_center, y_center, width, height = (float(token) for token in tokens[1:])
    except ValueError:
        return None, [LabelProblem("error", "non_numeric", line_number, f"Nilai bukan angka: {' '.join(tokens)}")]
    if not class_value.is_integer():
        return None, [LabelProblem("error", "class_not_integer", line_number, f"ID kelas bukan bilangan bulat: {tokens[0]}")]
    box = BoxAnnotation(int(class_value), x_center, y_center, width, height)
    return box, _validate_box(box, line_number)


def _validate_box(box: BoxAnnotation, line_number: int) -> list[LabelProblem]:
    problems = []
    if not 0 <= box.class_id < NUM_CLASSES:
        problems.append(LabelProblem("error", "class_out_of_range", line_number,
                                     f"ID kelas {box.class_id} di luar rentang 0-{NUM_CLASSES - 1}."))
    coordinates = (box.x_center, box.y_center, box.width, box.height)
    if any(value < -COORDINATE_TOLERANCE or value > 1 + COORDINATE_TOLERANCE for value in coordinates):
        problems.append(LabelProblem("error", "not_normalized", line_number,
                                     f"Koordinat di luar 0-1 (kemungkinan masih piksel): {coordinates}"))
        return problems
    if box.width <= 0 or box.height <= 0:
        problems.append(LabelProblem("error", "non_positive_size", line_number,
                                     f"Lebar/tinggi harus positif: w={box.width}, h={box.height}"))
    overflow = max(
        0 - (box.x_center - box.width / 2), (box.x_center + box.width / 2) - 1,
        0 - (box.y_center - box.height / 2), (box.y_center + box.height / 2) - 1,
    )
    if overflow > COORDINATE_TOLERANCE:
        severity = "warning" if overflow <= OUT_OF_BOUNDS_MANUAL_LIMIT else "error"
        problems.append(LabelProblem(severity, "box_out_of_image", line_number,
                                     f"Bounding box melewati batas gambar sebesar {overflow:.4f}."))
    return problems


def parse_label_file(label_path: Path) -> ParsedLabel:
    try:
        text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return ParsedLabel(problems=(LabelProblem("error", "unreadable_label", 0, str(error)),))
    boxes: list[BoxAnnotation] = []
    problems: list[LabelProblem] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = line.split()
        if not tokens:
            continue
        box, line_problems = _parse_line(tokens, line_number)
        problems.extend(line_problems)
        if box is not None:
            boxes.append(box)
    return ParsedLabel(tuple(boxes), tuple(problems))


@dataclass(frozen=True)
class ImageFingerprint:
    width: int
    height: int
    md5: str
    dhash: int


def fingerprint_image(image_path: Path) -> ImageFingerprint:
    """Buka dan verifikasi gambar; raise OSError/ValueError jika gambar rusak."""
    from PIL import Image, ImageOps

    raw_bytes = image_path.read_bytes()
    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        width, height = oriented.size
        grayscale = oriented.convert("L").resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BILINEAR)
    pixels = grayscale.tobytes()
    bits = 0
    for row in range(DHASH_SIZE):
        for column in range(DHASH_SIZE):
            left = pixels[row * (DHASH_SIZE + 1) + column]
            right = pixels[row * (DHASH_SIZE + 1) + column + 1]
            bits = (bits << 1) | int(left > right)
    return ImageFingerprint(width, height, hashlib.md5(raw_bytes).hexdigest(), bits)


def find_near_duplicate_pairs(dhashes: dict[str, int], max_distance: int) -> list[tuple[str, str, int]]:
    """Pasangan gambar dengan jarak Hamming dHash <= max_distance (termasuk duplikat persis)."""
    keys = sorted(dhashes)
    pairs = []
    for index, first in enumerate(keys):
        first_hash = dhashes[first]
        for second in keys[index + 1:]:
            distance = (first_hash ^ dhashes[second]).bit_count()
            if distance <= max_distance:
                pairs.append((first, second, distance))
    return pairs


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
