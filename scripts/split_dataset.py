"""Bagi gambar berlabel menjadi train/val/test (70/20/10) dengan menyalin file, bukan memindahkan.

Contoh:
    python scripts\\split_dataset.py --source data\\annotated --dry-run
    python scripts\\split_dataset.py --source data\\annotated --output data\\dataset_v2

Metode:
  1. Audit ulang sumber; berhenti jika ada error pasti salah.
  2. Kelompokkan gambar yang hampir identik (dHash) dan, opsional, satu sesi pemotretan
     (--group-regex) agar satu kelompok selalu jatuh ke split yang sama (anti kebocoran).
  3. Stratifikasi iteratif (greedy) di level kelompok: kelompok yang memuat kelas paling
     langka ditempatkan lebih dulu ke split yang paling kekurangan kelas tersebut.
     Ini stratifikasi pendekatan untuk data multi-label, bukan pembagian tepat per kelas;
     deviasi aktual dicatat di split_report.json.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_dataset import STATUS_EMPTY, STATUS_LABELED, ImageRecord, run_audit  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_DATASET_DIR, DEFAULT_NEAR_DUPLICATE_DISTANCE, EXPECTED_CLASSES, REPORTS_DIR,
    SPLIT_NAMES, SPLIT_REPORT_FILENAME, find_near_duplicate_pairs, timestamp, write_json,
)

DEFAULT_SEED = 42
# Nama ekspor Roboflow: [split__]<nama_asli>_<ext>.rf.<hash>; salinan augmentasi berbagi <nama_asli>.
ROBOFLOW_GROUP_REGEX = r"^(?:(?:train|valid|test)__)?(.+?)_(?:jpe?g|png|bmp|webp)\.rf\."
GROUP_REGEX_ALIASES = {"roboflow": ROBOFLOW_GROUP_REGEX}
DEFAULT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
RATIO_SUM_TOLERANCE = 1e-6
# Dengan rasio test 10%, kelas di bawah 10 gambar hampir pasti tidak muncul di test.
MIN_IMAGES_PER_CLASS = 10


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first: str, second: str) -> None:
        self.parent[self.find(first)] = self.find(second)


def build_groups(records: list[ImageRecord], near_dup_distance: int, group_regex: str | None) -> list[list[ImageRecord]]:
    by_key = {str(record.image_path): record for record in records}
    union_find = UnionFind(list(by_key))
    dhashes = {key: record.fingerprint.dhash for key, record in by_key.items()}
    for first, second, _ in find_near_duplicate_pairs(dhashes, near_dup_distance):
        union_find.union(first, second)
    if group_regex:
        pattern = re.compile(GROUP_REGEX_ALIASES.get(group_regex, group_regex), re.IGNORECASE)
        sessions: dict[str, str] = {}
        for key, record in by_key.items():
            match = pattern.search(record.image_path.stem)
            if match:
                # Tiap ekspor Roboflow menomori ulang dari 000001, jadi '000059' di folder
                # sumber berbeda adalah foto berbeda. Tanpa awalan folder, foto-foto itu
                # dikira satu dan dipaksa masuk split yang sama.
                stem = match.group(1) if match.groups() else match.group(0)
                session = f"{record.image_path.parent.parent.name}/{stem}"
                union_find.union(key, sessions.setdefault(session, key))
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for key, record in by_key.items():
        grouped[union_find.find(key)].append(record)
    return list(grouped.values())


def group_classes(group: list[ImageRecord]) -> set[int]:
    return {class_id for record in group for class_id in record.class_ids}


def balance_groups(groups: list[list[ImageRecord]], max_per_class: int, seed: int,
                   unit: str) -> tuple[list[list[ImageRecord]], dict]:
    """Batasi jumlah per kelas hingga max_per_class.

    unit='photo'  : 1 gambar per foto asli, lalu maksimal max_per_class foto per kelas.
                    Paling ketat secara metodologi, tetapi membuang salinan augmentasi.
    unit='image'  : pertahankan seluruh salinan augmentasi, tambahkan kelompok utuh sampai
                    jumlah GAMBAR mencapai max_per_class. Kelompok tetap utuh sehingga satu
                    foto asli tidak pernah tersebar lintas split.
    """
    rng = random.Random(seed)
    working = [[rng.choice(sorted(group, key=lambda record: str(record.image_path)))] for group in groups] \
        if unit == "photo" else [sorted(group, key=lambda record: str(record.image_path)) for group in groups]
    by_class: dict[int, list[list[ImageRecord]]] = defaultdict(list)
    multi_class = []
    for group in working:
        classes = group_classes(group)
        if len(classes) == 1:
            by_class[next(iter(classes))].append(group)
        else:
            multi_class.append(group)
    selected = list(multi_class)
    info = {"max_images_per_class": max_per_class, "balance_unit": unit,
            "images_before": sum(map(len, groups)), "unique_groups": len(groups),
            "multi_class_groups_kept": len(multi_class), "per_class": {}}
    for class_id, class_groups in sorted(by_class.items()):
        ordered = sorted(class_groups, key=lambda group: str(group[0].image_path))
        rng.shuffle(ordered)
        available = sum(map(len, ordered))
        chosen: list[list[ImageRecord]] = []
        taken = 0
        for group in ordered:
            if unit == "image" and taken + len(group) > max_per_class:
                continue  # lewati kelompok yang membuat jumlah melewati batas, jangan dipecah
            if unit == "photo" and taken >= max_per_class:
                break
            chosen.append(group)
            taken += len(group)
        selected.extend(chosen)
        info["per_class"][EXPECTED_CLASSES[class_id]] = {
            "available": available, "selected": taken, "groups_selected": len(chosen),
            "below_target": taken < max_per_class,
        }
    return selected, info


def assign_groups(groups: list[list[ImageRecord]], ratios: dict[str, float], seed: int) -> dict[str, list[ImageRecord]]:
    class_image_totals = Counter(class_id for group in groups for record in group for class_id in set(record.class_ids))
    total_images = sum(len(group) for group in groups)
    class_demand = {split: {class_id: ratio * count for class_id, count in class_image_totals.items()}
                    for split, ratio in ratios.items()}
    image_demand = {split: ratio * total_images for split, ratio in ratios.items()}

    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda group: (min((class_image_totals[c] for c in group_classes(group)), default=total_images), -len(group)))

    assignment: dict[str, list[ImageRecord]] = {split: [] for split in ratios}
    for group in ordered:
        classes = group_classes(group)
        if classes:
            rarest = min(classes, key=lambda class_id: class_image_totals[class_id])
            chosen = max(ratios, key=lambda split: (class_demand[split][rarest], image_demand[split]))
        else:
            chosen = max(ratios, key=lambda split: image_demand[split])
        assignment[chosen].extend(group)
        image_demand[chosen] -= len(group)
        for record in group:
            for class_id in set(record.class_ids):
                class_demand[chosen][class_id] -= 1
    return assignment


def distribution(assignment: dict[str, list[ImageRecord]]) -> dict:
    result = {}
    for split, records in assignment.items():
        objects = Counter(class_id for record in records for class_id in record.class_ids)
        images = Counter(class_id for record in records for class_id in set(record.class_ids))
        result[split] = {
            "images": len(records),
            "negative_images": sum(not record.class_ids for record in records),
            "per_class": {name: {"images": images[class_id], "objects": objects[class_id]}
                          for class_id, name in enumerate(EXPECTED_CLASSES)},
        }
    return result


def class_ratio_deviation(dist: dict, ratios: dict[str, float]) -> dict:
    deviations = {}
    for name in EXPECTED_CLASSES:
        total = sum(dist[split]["per_class"][name]["images"] for split in ratios)
        if total:
            deviations[name] = {split: round(dist[split]["per_class"][name]["images"] / total - ratio, 4)
                                for split, ratio in ratios.items()}
    return deviations


def safety_problems(candidates: list[ImageRecord], dist: dict, allowed_empty: set[str]) -> list[str]:
    problems = []
    image_counts = Counter(class_id for record in candidates for class_id in set(record.class_ids))
    for class_id, name in enumerate(EXPECTED_CLASSES):
        if image_counts[class_id] == 0 and name in allowed_empty:
            continue
        if image_counts[class_id] < MIN_IMAGES_PER_CLASS:
            problems.append(f"Kelas {class_id} '{name}' hanya punya {image_counts[class_id]} gambar berlabel (minimal {MIN_IMAGES_PER_CLASS}).")
            continue
        for split in SPLIT_NAMES:
            if dist[split]["per_class"][name]["images"] == 0:
                problems.append(f"Kelas '{name}' tidak muncul di split '{split}' (kelompok near-duplicate terlalu besar?).")
    return problems


def output_name(record: ImageRecord, sources: list[Path]) -> str:
    """Nama unik dari path relatif agar file bernama sama dari folder berbeda tidak saling timpa."""
    source = next(source for source in sources if record.image_path.is_relative_to(source))
    relative = record.image_path.relative_to(source)
    stem = "__".join([*relative.parent.parts, relative.stem])
    return re.sub(r"[^\w\-.]", "_", stem)


def existing_split_files(output_dir: Path) -> list[Path]:
    folders = [output_dir / kind / split for kind in ("images", "labels") for split in SPLIT_NAMES]
    return [path for folder in folders if folder.is_dir() for path in folder.iterdir()]


def copy_split(assignment: dict[str, list[ImageRecord]], sources: list[Path], output_dir: Path) -> list[list[str]]:
    manifest = []
    for split, records in assignment.items():
        image_dir, label_dir = output_dir / "images" / split, output_dir / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for record in records:
            name = output_name(record, sources)
            shutil.copy2(record.image_path, image_dir / f"{name}{record.image_path.suffix.lower()}")
            shutil.copy2(record.label_path, label_dir / f"{name}.txt")
            manifest.append([split, str(record.image_path), str(record.label_path), name])
    return manifest


def write_data_yaml_if_missing(output_dir: Path) -> None:
    data_yaml = output_dir / "data.yaml"
    if data_yaml.exists():
        return
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in enumerate(EXPECTED_CLASSES))
    data_yaml.write_text(f"path: {output_dir}\n\ntrain: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n",
                         encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split dataset YOLO 70/20/10 secara reproducible dan anti-kebocoran.")
    parser.add_argument("--source", type=Path, action="append", required=True, help="Folder gambar berlabel (boleh diulang)")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_DIR, help="Folder dataset tujuan")
    parser.add_argument("--train", type=float, default=DEFAULT_RATIOS["train"])
    parser.add_argument("--val", type=float, default=DEFAULT_RATIOS["val"])
    parser.add_argument("--test", type=float, default=DEFAULT_RATIOS["test"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--near-dup-distance", type=int, default=DEFAULT_NEAR_DUPLICATE_DISTANCE)
    parser.add_argument("--group-regex", help=r"Regex sesi dari nama file, mis. '^(IMG_\d{8})', atau 'roboflow' untuk "
                                              "mengelompokkan salinan augmentasi dari foto asli yang sama")
    parser.add_argument("--max-images-per-class", type=int,
                        help="Seragamkan jumlah tiap kelas hingga maksimal N (sebelum split)")
    parser.add_argument("--balance-unit", choices=("image", "photo"), default="image",
                        help="'image' (default): batasi jumlah gambar, salinan augmentasi dipertahankan. "
                             "'photo': 1 gambar per foto asli, batasi jumlah foto asli.")
    parser.add_argument("--include-empty-labels", action="store_true",
                        help="Sertakan label kosong sebagai gambar negatif (hanya jika sudah diverifikasi manual)")
    parser.add_argument("--allow-empty-class", action="append", default=[], choices=EXPECTED_CLASSES, metavar="NAMA_KELAS",
                        help="Izinkan kelas ini tanpa data sama sekali (boleh diulang). Model yang dihasilkan bersifat interim.")
    parser.add_argument("--resplit", action="store_true", help="Izinkan sumber yang sudah berupa split (mis. ekspor Roboflow)")
    parser.add_argument("--dry-run", action="store_true", help="Hanya buat laporan, tanpa menyalin file")
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace, sources: list[Path], output_dir: Path) -> list[str]:
    problems = []
    if abs(args.train + args.val + args.test - 1) > RATIO_SUM_TOLERANCE:
        problems.append(f"Rasio harus berjumlah 1, sekarang {args.train + args.val + args.test}.")
    problems += [f"Folder sumber tidak ditemukan: {source}" for source in sources if not source.is_dir()]
    if not args.resplit and any(set(source.parts) & set(SPLIT_NAMES) or (source / "train").is_dir() for source in sources):
        problems.append("Sumber tampak sudah berupa split (train/val/test). Audit dulu; gunakan --resplit jika memang perlu dibagi ulang.")
    if any(output_dir == source or output_dir in source.parents for source in sources):
        problems.append("Folder output tidak boleh sama dengan/induk dari folder sumber.")
    if not args.dry_run and existing_split_files(output_dir):
        problems.append(f"{output_dir} sudah berisi hasil split. Tidak akan ditimpa: pilih --output baru (mis. data\\dataset_v2) "
                        "atau kosongkan folder images/ dan labels/ secara manual jika memang ingin mengganti.")
    return problems


def select_candidates(records: list[ImageRecord], include_empty: bool) -> list[ImageRecord]:
    allowed = {STATUS_LABELED, STATUS_EMPTY} if include_empty else {STATUS_LABELED}
    return [record for record in records if record.status in allowed and not record.has_errors]


def print_distribution(dist: dict) -> None:
    header = f"{'kelas':<22}" + "".join(f"{split:>16}" for split in SPLIT_NAMES)
    print(header + "\n" + "-" * len(header))
    for name in EXPECTED_CLASSES:
        cells = "".join(f"{dist[s]['per_class'][name]['images']:>7} img/{dist[s]['per_class'][name]['objects']:>4} obj" for s in SPLIT_NAMES)
        print(f"{name:<22}{cells}")
    print("total gambar          " + "".join(f"{dist[split]['images']:>16}" for split in SPLIT_NAMES))


def main() -> int:
    args = parse_args()
    sources = [source.resolve() for source in args.source]
    output_dir = args.output.resolve()
    ratios = {"train": args.train, "val": args.val, "test": args.test}
    input_problems = validate_inputs(args, sources, output_dir)
    if input_problems:
        print("SPLIT DIBATALKAN:\n  - " + "\n  - ".join(input_problems))
        return 2

    records, _, audit_summary = run_audit(sources, args.near_dup_distance)
    if audit_summary["errors_definite"]:
        print(f"SPLIT DIBATALKAN: audit menemukan {audit_summary['errors_definite']} error pasti salah. "
              "Jalankan scripts\\audit_dataset.py untuk detail dan perbaiki dulu.")
        return 2
    candidates = select_candidates(records, args.include_empty_labels)
    candidate_ids = {id(record) for record in candidates}
    excluded = Counter(record.status for record in records if id(record) not in candidate_ids)
    print(f"Kandidat split: {len(candidates)} gambar | dikecualikan: {dict(excluded)}")

    groups = build_groups(candidates, args.near_dup_distance, args.group_regex)
    group_count, multi_image_groups = len(groups), sum(len(group) > 1 for group in groups)
    balancing = None
    if args.max_images_per_class:
        groups, balancing = balance_groups(groups, args.max_images_per_class, args.seed, args.balance_unit)
        unit_label = "gambar" if args.balance_unit == "image" else "foto unik"
        for name, counts in balancing["per_class"].items():
            note = "  <- di bawah target" if counts["below_target"] else ""
            print(f"  seragamkan {name:<22} tersedia {counts['available']:>5} {unit_label} -> dipilih "
                  f"{counts['selected']:>4} ({counts['groups_selected']} kelompok){note}")
    assignment = assign_groups(groups, ratios, args.seed)
    dist = distribution(assignment)
    allowed_empty = set(args.allow_empty_class)
    selected_records = [record for group in groups for record in group]
    problems = safety_problems(selected_records, dist, allowed_empty)
    empty_classes = [name for name in EXPECTED_CLASSES if not sum(dist[s]["per_class"][name]["images"] for s in SPLIT_NAMES)]
    report = {
        "created": timestamp(), "seed": args.seed, "ratios": ratios, "sources": [str(s) for s in sources],
        "empty_classes": empty_classes, "interim_dataset": bool(empty_classes), "balancing": balancing,
        "output": str(output_dir), "near_dup_distance": args.near_dup_distance, "group_regex": args.group_regex,
        "include_empty_labels": args.include_empty_labels, "candidates": len(candidates), "excluded": dict(excluded),
        "groups": group_count, "multi_image_groups": multi_image_groups, "selected_images": len(selected_records),
        "method": "iterative greedy stratification at group level (approximate)",
        "distribution": dist, "class_ratio_deviation": class_ratio_deviation(dist, ratios),
        "problems": problems, "ready": not problems and not args.dry_run,
    }
    print_distribution(dist)
    print(f"Kelompok foto asli: {group_count} ({multi_image_groups} berisi >1 gambar: salinan augmentasi/duplikat)")

    if problems or args.dry_run:
        report_path = REPORTS_DIR / f"split_dryrun_{timestamp()}.json"
        write_json(report_path, report)
        if problems:
            print("SPLIT TIDAK AMAN, tidak ada file yang disalin:\n  - " + "\n  - ".join(problems))
        print(f"Laporan: {report_path}")
        return 2 if problems else 0

    manifest = copy_split(assignment, sources, output_dir)
    with (output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([["split", "source_image", "source_label", "output_name"], *manifest])
    write_json(output_dir / SPLIT_REPORT_FILENAME, report)
    write_data_yaml_if_missing(output_dir)
    print(f"Split selesai: {output_dir} (manifest + {SPLIT_REPORT_FILENAME} tersimpan)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
