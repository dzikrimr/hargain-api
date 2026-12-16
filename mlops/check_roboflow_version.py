"""Cek apakah ada versi dataset Roboflow baru dibanding models/model_metadata.json."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
ROBOFLOW_API_BASE = os.getenv("ROBOFLOW_API_BASE_URL", "https://api.roboflow.com").rstrip("/")


def resolve_workspace_and_project(
    api_key: str,
    project_id: str,
    workspace: str | None = None,
    session: requests.Session | None = None,
) -> tuple[str, str]:
    """Temukan nama workspace Roboflow secara otomatis bila ROBOFLOW_WORKSPACE kosong."""
    if workspace and workspace.strip():
        return workspace.strip(), project_id.strip()

    http = session or requests.Session()
    resp = http.get(f"{ROBOFLOW_API_BASE}/", params={"api_key": api_key}, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    ws = data.get("workspace")
    if not ws:
        raise RuntimeError("Gagal mendeteksi ROBOFLOW_WORKSPACE dari API key. Setel ROBOFLOW_WORKSPACE secara eksplisit.")
    return str(ws), project_id.strip()


def fetch_latest_roboflow_version(
    api_key: str,
    workspace: str,
    project_id: str,
    session: requests.Session | None = None,
) -> int:
    """Ambil nomor versi dataset tertinggi yang sudah di-generate pada project Roboflow."""
    http = session or requests.Session()
    url = f"{ROBOFLOW_API_BASE}/{workspace}/{project_id}"
    resp = http.get(url, params={"api_key": api_key}, timeout=25)
    resp.raise_for_status()
    payload = resp.json()

    versions = payload.get("versions") or []
    version_numbers: list[int] = []
    for item in versions:
        ver_id = str(item.get("id", ""))
        # Format umum Roboflow: "workspace/project/3"
        parts = ver_id.strip("/").split("/")
        if parts and parts[-1].isdigit():
            version_numbers.append(int(parts[-1]))
        elif isinstance(item.get("version"), int):
            version_numbers.append(int(item["version"]))

    if not version_numbers:
        return 0
    return max(version_numbers)


def load_current_metadata(metadata_path: Path = DEFAULT_METADATA_PATH) -> dict[str, Any]:
    if not metadata_path.exists():
        return {"model_version": "v18", "roboflow_version": 0, "metrics": {"map50": 0.80}}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def evaluate_retrain_trigger(
    current_version: int,
    latest_version: int,
    force: bool = False,
    override_version: int | None = None,
) -> tuple[bool, int, str]:
    target = override_version if (override_version and override_version > 0) else latest_version
    if target <= 0:
        return False, 0, "Belum ada versi dataset yang di-generate di Roboflow."
    if force:
        return True, target, f"Force retrain aktif untuk dataset Roboflow versi v{target}."
    if target > current_version:
        return True, target, f"Terdeteksi dataset Roboflow baru: v{target} (aktif saat ini: v{current_version})."
    return False, target, f"Tidak ada versi baru (Roboflow v{target} <= aktif v{current_version})."


def _write_github_output(outputs: dict[str, Any]) -> None:
    gh_out = os.getenv("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        for key, val in outputs.items():
            fh.write(f"{key}={val}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Cek versi dataset terbaru di Roboflow.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--force", action="store_true", help="Paksa retrain meski versi sama.")
    parser.add_argument("--version", type=int, default=0, help="Override nomor versi Roboflow tertentu.")
    args = parser.parse_args()

    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    project_id = os.getenv("ROBOFLOW_PROJECT_ID", "").strip()
    workspace_env = os.getenv("ROBOFLOW_WORKSPACE", "").strip() or None

    if not api_key or not project_id:
        print("ERROR: ROBOFLOW_API_KEY dan ROBOFLOW_PROJECT_ID wajib disetel.", file=sys.stderr)
        return 1

    meta = load_current_metadata(args.metadata)
    current_ver = int(meta.get("roboflow_version", 0))
    workspace, project = resolve_workspace_and_project(api_key, project_id, workspace_env)
    latest_ver = fetch_latest_roboflow_version(api_key, workspace, project)

    should_retrain, target_ver, reason = evaluate_retrain_trigger(
        current_version=current_ver,
        latest_version=latest_ver,
        force=args.force,
        override_version=args.version if args.version > 0 else None,
    )

    result = {
        "should_retrain": "true" if should_retrain else "false",
        "workspace": workspace,
        "project": project,
        "current_version": current_ver,
        "latest_version": latest_ver,
        "target_version": target_ver,
        "reason": reason,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    _write_github_output(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
