"""Audit gambar dan anotasi YOLO tanpa mengubah satu file pun.

Contoh:
    python scripts\\audit_dataset.py --source data\\annotated
    python scripts\\audit_dataset.py --source data\\raw --source data\\dataset_v2\\images

Hasil: reports\\audit_<timestamp>\\{audit_report.json, audit_issues.csv, audit_images.csv}
Exit code 1 jika ada temuan berkategori "error" (pasti salah).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA_DIR, DEFAULT_DATASET_DIR, DEFAULT_NEAR_DUPLICATE_DISTANCE, EXPECTED_CLASSES, REPORTS_DIR,
    ImageFingerprint, ParsedLabel, find_label_for_image, find_near_duplicate_pairs,
    fingerprint_image, image_dir_to_label_dir, list_images, parse_label_file, timestamp, write_json,
)

STATUS_LABELED = "labeled"
STATUS_EMPTY = "empty_label"
STATUS_MISSING = "missing_label"
STATUS_CORRUPT = "corrupt_image"
LABELIMG_CLASSES_FILE = "classes.txt"


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    path: str
    message: str


@dataclass
class ImageRecord:
    image_path: Path
    label_path: Path | None
    status: str
    parsed: ParsedLabel | None = None
    fingerprint: ImageFingerprint | None = None
    issues: list[Issue] = field(default_factory=list)

    @property
    def class_ids(self) -> list[int]:
        return [box.class_id for box in self.parsed.boxes] if self.parsed else []

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)


def folder_class_hint(image_path: Path) -> str | None:
    """Nama kelas dari folder induk (mis. data/raw/bawang_merah/x.jpg), jika ada."""
    return next((part for part in reversed(image_path.parent.parts) if part in EXPECTED_CLASSES), None)


def inspect_label(record: ImageRecord) -> None:
    parsed = parse_label_file(record.label_path)
    record.parsed = parsed
    label = str(record.label_path)
    for problem in parsed.problems:
        record.issues.append(Issue(problem.severity, problem.code, label, f"baris {problem.line_number}: {problem.message}"))
    if parsed.is_empty:
        record.status = STATUS_EMPTY
        record.issues.append(Issue("warning", "empty_label", label,
                                   "Label kosong: pastikan ini gambar negatif yang disengaja, bukan anotasi yang belum selesai."))
        return
    hint = folder_class_hint(record.image_path)
    foreign_ids = sorted({box.class_id for box in parsed.boxes
                          if hint and 0 <= box.class_id < len(EXPECTED_CLASSES) and EXPECTED_CLASSES[box.class_id] != hint})
    if foreign_ids:
        names = ", ".join(f"{class_id}={EXPECTED_CLASSES[class_id]}" for class_id in foreign_ids)
        record.issues.append(Issue("warning", "class_folder_mismatch", label,
                                   f"Gambar ada di folder '{hint}' tetapi berisi kelas {names}. Cek pemetaan ID atau isi gambar."))


def scan_image(image_path: Path) -> ImageRecord:
    record = ImageRecord(image_path, find_label_for_image(image_path), STATUS_LABELED)
    try:
        record.fingerprint = fingerprint_image(image_path)
    except Exception as error:  # PIL melempar berbagai tipe error untuk file rusak
        record.status = STATUS_CORRUPT
        record.issues.append(Issue("error", "corrupt_image", str(image_path), f"Gambar tidak dapat dibuka: {error}"))
        return record
    if record.label_path is None:
        record.status = STATUS_MISSING
        record.issues.append(Issue("warning", "missing_label", str(image_path),
                                   "Belum ada file anotasi. Tidak akan dipakai untuk training dan TIDAK dianggap gambar negatif."))
        return record
    inspect_label(record)
    return record


def scan_sources(sources: list[Path]) -> list[ImageRecord]:
    images = sorted({image for source in sources for image in list_images(source)})
    records = []
    for index, image_path in enumerate(images, start=1):
        records.append(scan_image(image_path))
        if index % 200 == 0:
            print(f"  ... {index}/{len(images)} gambar diperiksa")
    return records


def label_roots(sources: list[Path]) -> set[Path]:
    return {root for source in sources for root in (source, image_dir_to_label_dir(source)) if root.is_dir()}


def find_orphan_labels(sources: list[Path], records: list[ImageRecord]) -> list[Issue]:
    used = {record.label_path.resolve() for record in records if record.label_path}
    issues = []
    for root in label_roots(sources):
        for label in sorted(root.rglob("*.txt")):
            if label.name.lower() == LABELIMG_CLASSES_FILE or label.resolve() in used:
                continue
            issues.append(Issue("warning", "orphan_label", str(label), "File label tanpa gambar pasangan."))
    return issues


def check_classes_txt(sources: list[Path]) -> list[Issue]:
    """LabelImg menyimpan urutan kelasnya sendiri; urutan berbeda berarti ID kelas salah arti."""
    issues = []
    for root in label_roots(sources):
        for classes_file in sorted(root.rglob(LABELIMG_CLASSES_FILE)):
            names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if names != list(EXPECTED_CLASSES[:len(names)]) or len(names) > len(EXPECTED_CLASSES):
                issues.append(Issue("error", "classes_txt_mismatch", str(classes_file),
                                    f"Urutan kelas {names} tidak sama dengan data.yaml. ID di label folder ini perlu dipetakan ulang."))
    return issues


def find_name_collisions(records: list[ImageRecord]) -> list[Issue]:
    by_stem: dict[str, list[Path]] = defaultdict(list)
    for record in records:
        by_stem[record.image_path.stem.lower()].append(record.image_path)
    issues = []
    for stem, paths in sorted(by_stem.items()):
        if len(paths) < 2:
            continue
        same_folder = len({path.parent for path in paths}) < len(paths)
        severity, reason = ("error", "berbagi satu file label .txt di folder yang sama") if same_folder \
            else ("warning", "akan bentrok jika digabung ke satu folder")
        issues.append(Issue(severity, "filename_collision", "; ".join(map(str, paths)), f"Nama '{stem}' {reason}."))
    return issues


def find_duplicates(records: list[ImageRecord], max_distance: int) -> list[Issue]:
    dhashes = {str(record.image_path): record.fingerprint.dhash for record in records if record.fingerprint}
    md5s = {str(record.image_path): record.fingerprint.md5 for record in records if record.fingerprint}
    issues = []
    for first, second, distance in find_near_duplicate_pairs(dhashes, max_distance):
        exact = md5s[first] == md5s[second]
        code = "exact_duplicate" if exact else "near_duplicate"
        detail = "isi file identik" if exact else f"jarak dHash {distance}"
        issues.append(Issue("warning", code, f"{first}; {second}", f"Gambar kembar/hampir identik ({detail})."))
    return issues


def summarize(records: list[ImageRecord], issues: list[Issue], sources: list[Path]) -> dict:
    extension_counts = Counter(record.image_path.suffix.lower() for record in records)
    status_counts = Counter(record.status for record in records)
    usable = [record for record in records if record.status == STATUS_LABELED and not record.has_errors]
    object_counts = Counter(class_id for record in usable for class_id in record.class_ids)
    image_counts = Counter(class_id for record in usable for class_id in set(record.class_ids))
    per_folder: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        per_folder[str(record.image_path.parent)].update(record.class_ids)
    error_count = sum(issue.severity == "error" for issue in issues)
    return {
        "sources": [str(source) for source in sources],
        "total_images": len(records),
        "images_by_extension": dict(extension_counts),
        "images_by_status": dict(status_counts),
        "usable_labeled_images": len(usable),
        "issue_counts": dict(Counter(f"{issue.severity}:{issue.code}" for issue in issues)),
        "errors_definite": error_count,
        "warnings_manual_review": len(issues) - error_count,
        "per_class": {name: {"objects": object_counts[class_id], "images": image_counts[class_id]}
                      for class_id, name in enumerate(EXPECTED_CLASSES)},
        "class_ids_per_folder": {folder: dict(sorted(counts.items())) for folder, counts in sorted(per_folder.items())},
        "ready_for_split": error_count == 0 and bool(usable),
    }


def write_reports(output_dir: Path, summary: dict, records: list[ImageRecord], issues: list[Issue]) -> None:
    write_json(output_dir / "audit_report.json", {"summary": summary, "issues": [issue.__dict__ for issue in issues]})
    with (output_dir / "audit_issues.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["severity", "code", "path", "message"])
        writer.writeheader()
        writer.writerows(issue.__dict__ for issue in sorted(issues, key=lambda item: (item.severity, item.code)))
    with (output_dir / "audit_images.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label", "status", "num_boxes", "class_ids", "width", "height", "md5"])
        for record in records:
            fingerprint = record.fingerprint
            writer.writerow([record.image_path, record.label_path or "", record.status, len(record.class_ids),
                             " ".join(map(str, sorted(set(record.class_ids)))),
                             fingerprint.width if fingerprint else "", fingerprint.height if fingerprint else "",
                             fingerprint.md5 if fingerprint else ""])


def print_summary(summary: dict, output_dir: Path) -> None:
    print("\n=== Ringkasan audit ===")
    print(f"Total gambar           : {summary['total_images']} {summary['images_by_extension']}")
    print(f"Status                 : {summary['images_by_status']}")
    print(f"Siap dipakai (berlabel): {summary['usable_labeled_images']}")
    print(f"Error pasti salah      : {summary['errors_definite']}")
    print(f"Perlu cek manual       : {summary['warnings_manual_review']}")
    for code, count in sorted(summary["issue_counts"].items()):
        print(f"    {code:<40} {count}")
    print("\nObjek per kelas (hanya gambar berlabel tanpa error):")
    for class_id, (name, counts) in enumerate(summary["per_class"].items()):
        print(f"  {class_id} {name:<22} objek={counts['objects']:<6} gambar={counts['images']}")
    print(f"\nSiap untuk split: {'YA' if summary['ready_for_split'] else 'TIDAK'}")
    print(f"Laporan: {output_dir}")


def run_audit(sources: list[Path], near_dup_distance: int) -> tuple[list[ImageRecord], list[Issue], dict]:
    print(f"Mengaudit: {', '.join(map(str, sources))}")
    records = scan_sources(sources)
    issues = [issue for record in records for issue in record.issues]
    issues += find_orphan_labels(sources, records) + check_classes_txt(sources)
    issues += find_name_collisions(records) + find_duplicates(records, near_dup_distance)
    return records, issues, summarize(records, issues, sources)


def default_sources() -> list[Path]:
    candidates = [DATA_DIR / "annotated", DATA_DIR / "raw", DEFAULT_DATASET_DIR / "images"]
    return [path for path in candidates if path.is_dir()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit dataset gambar + anotasi YOLO (read-only).")
    parser.add_argument("--source", type=Path, action="append", help=f"Folder gambar (boleh diulang). Default: data/annotated, data/raw, {DEFAULT_DATASET_DIR.relative_to(DATA_DIR.parent)}/images")
    parser.add_argument("--output", type=Path, help="Folder laporan. Default: reports/audit_<timestamp>")
    parser.add_argument("--near-dup-distance", type=int, default=DEFAULT_NEAR_DUPLICATE_DISTANCE, help="Batas jarak dHash untuk near-duplicate")
    args = parser.parse_args()

    sources = [source.resolve() for source in (args.source or default_sources())]
    missing = [source for source in sources if not source.is_dir()]
    if missing:
        print(f"Folder sumber tidak ditemukan: {', '.join(map(str, missing))}")
        return 2
    records, issues, summary = run_audit(sources, args.near_dup_distance)
    output_dir = (args.output or REPORTS_DIR / f"audit_{timestamp()}").resolve()
    write_reports(output_dir, summary, records, issues)
    print_summary(summary, output_dir)
    if not records:
        print("PERINGATAN: tidak ada gambar ditemukan di folder sumber.")
    return 1 if summary["errors_definite"] else 0


if __name__ == "__main__":
    sys.exit(main())
