"""Layanan pengambilan & parsing data harga pangan (utama: SISKAPERBAPO Kabupaten Malang, cadangan: PIHPS Bank Indonesia)."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from html import unescape
from typing import Any

import requests

from app.core.config import (
    COMMODITY_MAPPINGS,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_PASAR_LABEL,
    DEFAULT_PRICE_TYPE_ID,
    DEFAULT_PROVINCE_ID,
    DEFAULT_REGENCY_ID,
    DEFAULT_SISKAPERBAPO_KABKOTA,
    DEFAULT_WILAYAH_LABEL,
    PIHPS_GRID_URL,
    PIHPS_PAGE_URL,
    PIHPS_SOURCE_NAME,
    REQUEST_TIMEOUT_SECONDS,
    SISKAPERBAPO_PAGE_URL,
    SISKAPERBAPO_SOURCE_NAME,
    SISKAPERBAPO_TABLE_URL,
    WIB_TZ,
)

logger = logging.getLogger(__name__)


class ScraperError(RuntimeError):
    """Kesalahan saat mengambil atau mem-parsing data dari PIHPS Bank Indonesia."""


def now_wib() -> datetime:
    return datetime.now(WIB_TZ)


def today_wib_str() -> str:
    return now_wib().strftime("%Y-%m-%d")


def _normalize_name(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def parse_rupiah_int(raw_text: Any) -> int | None:
    """Konversi format angka PIHPS/Indonesia (mis. '45,000', '138.750', '-1,200') ke integer."""
    if raw_text is None:
        return None
    if isinstance(raw_text, bool):
        return None
    if isinstance(raw_text, (int, float)):
        return int(round(raw_text))
    text = str(raw_text).strip()
    if not text or text in {"-", "N/A", "null", "None"}:
        return None
    negative = text.startswith("-")
    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return None
    value = int(digits)
    return -value if negative else value


def _parse_pihps_date_key(key: str) -> date | None:
    """Parse kolom tanggal PIHPS format 'DD/MM/YYYY' menjadi objek date."""
    match = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", key.strip())
    if not match:
        return None
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _extract_latest_two_prices(row: dict[str, Any], sorted_date_cols: list[tuple[date, str]]) -> tuple[int | None, str | None, int | None]:
    """Ambil (harga_terbaru, tanggal_iso_terbaru, harga_sebelumnya) dari kolom tanggal PIHPS."""
    valid_points: list[tuple[str, int]] = []
    for dt, col_key in sorted_date_cols:
        val = parse_rupiah_int(row.get(col_key))
        if val is not None and val > 0:
            valid_points.append((dt.isoformat(), val))

    if not valid_points:
        return None, None, None

    latest_date, latest_price = valid_points[-1]
    prev_price = valid_points[-2][1] if len(valid_points) >= 2 else None
    return latest_price, latest_date, prev_price


def parse_pihps_grid_payload(
    payload: dict[str, Any],
    requested_date: str,
    province_id: int = DEFAULT_PROVINCE_ID,
    regency_id: int = DEFAULT_REGENCY_ID,
    price_type_id: int = DEFAULT_PRICE_TYPE_ID,
) -> dict[str, Any]:
    """Parse JSON respons PIHPS GetGridDataDaerah dan petakan ke 10 kelas model."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ScraperError("Struktur respons PIHPS berubah: field 'data' bukan list yang valid.")

    rows: list[dict[str, Any]] = payload["data"]
    if not rows:
        raise ScraperError("PIHPS mengembalikan data kosong untuk rentang tanggal dan wilayah tersebut.")

    # Kumpulkan seluruh kolom tanggal (format DD/MM/YYYY) dan urutkan kronologis
    date_col_map: dict[date, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for key in row:
            parsed_dt = _parse_pihps_date_key(str(key))
            if parsed_dt is not None:
                date_col_map[parsed_dt] = str(key)

    sorted_date_cols = sorted(date_col_map.items(), key=lambda item: item[0])
    if not sorted_date_cols:
        raise ScraperError("Tidak ada kolom tanggal harga (DD/MM/YYYY) pada respons PIHPS.")

    all_rows: list[dict[str, Any]] = []
    by_normalized_name: dict[str, dict[str, Any]] = {}
    latest_dates_seen: list[str] = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue

        harga_sekarang, tanggal_baris, harga_kemarin = _extract_latest_two_prices(row, sorted_date_cols)
        if tanggal_baris:
            latest_dates_seen.append(tanggal_baris)

        perubahan_rp = (
            harga_sekarang - harga_kemarin
            if harga_sekarang is not None and harga_kemarin is not None
            else None
        )
        perubahan_persen = None
        if perubahan_rp is not None and harga_kemarin and harga_kemarin > 0:
            pct = (perubahan_rp / harga_kemarin) * 100.0
            perubahan_persen = f"{pct:.2f}%".replace(".", ",")

        row_data = {
            "commodity_id": str(row.get("id") or row.get("no") or ""),
            "nama_komoditas": name,
            "satuan": "kg",
            "harga_kemarin": harga_kemarin,
            "harga_sekarang": harga_sekarang,
            "perubahan_rp": perubahan_rp,
            "perubahan_persen": perubahan_persen,
            "tanggal_data": tanggal_baris,
        }
        all_rows.append(row_data)
        by_normalized_name[_normalize_name(name)] = row_data

    if not all_rows:
        raise ScraperError("Tidak ada baris komoditas valid yang berhasil diekstrak dari PIHPS.")

    tanggal_data = max(latest_dates_seen) if latest_dates_seen else requested_date
    waktu_pembaruan = now_wib().isoformat(timespec="seconds")
    wilayah_label = DEFAULT_WILAYAH_LABEL if regency_id == DEFAULT_REGENCY_ID else f"regency_{regency_id}"
    pasar_label = DEFAULT_PASAR_LABEL if price_type_id == DEFAULT_PRICE_TYPE_ID else f"price_type_{price_type_id}"

    mapped_commodities: dict[str, dict[str, Any]] = {}
    valid_mapped_count = 0

    for mapping in COMMODITY_MAPPINGS:
        candidates = [_normalize_name(mapping.nama_pihps)]
        candidates.extend(_normalize_name(alias) for alias in mapping.pihps_aliases)
        matched_row = next((by_normalized_name[c] for c in candidates if c in by_normalized_name), None)

        if matched_row is None:
            mapped_commodities[mapping.nama_kelas] = {
                "id_komoditas": f"pihps_{regency_id}:{mapping.nama_kelas}",
                "nama_kelas_model": mapping.nama_kelas,
                "label_tampilan": mapping.label_tampilan,
                "nama_komoditas_pihps": None,
                "harga_per_kg": None,
                "harga_kemarin": None,
                "perubahan_rp": None,
                "perubahan_persen": None,
                "satuan": "kg",
                "wilayah": wilayah_label,
                "pasar": pasar_label,
                "tanggal_data": tanggal_data,
                "waktu_pembaruan": waktu_pembaruan,
                "harga_tersedia": False,
                "keterangan": f"Komoditas belum tersedia pada data PIHPS {wilayah_label}.",
            }
            continue

        harga_sekarang = matched_row["harga_sekarang"]
        is_valid_price = harga_sekarang is not None and harga_sekarang > 0
        if is_valid_price:
            valid_mapped_count += 1
            keterangan = None
        else:
            keterangan = "Harga pada sumber PIHPS tidak valid atau belum dipublikasikan."

        mapped_commodities[mapping.nama_kelas] = {
            "id_komoditas": f"pihps_{regency_id}:{mapping.nama_kelas}",
            "nama_kelas_model": mapping.nama_kelas,
            "label_tampilan": mapping.label_tampilan,
            "nama_komoditas_pihps": matched_row["nama_komoditas"],
            "harga_per_kg": harga_sekarang if is_valid_price else None,
            "harga_kemarin": matched_row["harga_kemarin"],
            "perubahan_rp": matched_row["perubahan_rp"],
            "perubahan_persen": matched_row["perubahan_persen"],
            "satuan": "kg",
            "wilayah": wilayah_label,
            "pasar": pasar_label,
            "tanggal_data": matched_row["tanggal_data"] or tanggal_data,
            "waktu_pembaruan": waktu_pembaruan,
            "harga_tersedia": is_valid_price,
            "keterangan": keterangan,
        }

    if valid_mapped_count == 0:
        raise ScraperError(
            "Validasi gagal: tidak ada satupun komoditas penelitian yang memiliki harga valid di PIHPS."
        )

    return {
        "sumber": PIHPS_SOURCE_NAME,
        "url_sumber": PIHPS_PAGE_URL,
        "province_id": province_id,
        "regency_id": regency_id,
        "price_type_id": price_type_id,
        "wilayah": wilayah_label,
        "pasar": pasar_label,
        "daftar_pasar": f"{pasar_label} ({wilayah_label})",
        "tanggal_data": tanggal_data,
        "waktu_pembaruan": waktu_pembaruan,
        "jumlah_komoditas_valid": valid_mapped_count,
        "komoditas": mapped_commodities,
        "semua_komoditas_sumber": all_rows,
    }


def parse_siskaperbapo_html(
    html_text: str,
    tanggal_data: str,
    kabkota: str = DEFAULT_SISKAPERBAPO_KABKOTA,
    province_id: int = DEFAULT_PROVINCE_ID,
    regency_id: int = DEFAULT_REGENCY_ID,
    price_type_id: int = DEFAULT_PRICE_TYPE_ID,
) -> dict[str, Any]:
    """Parse tabel HTML SISKAPERBAPO Jawa Timur (Kabupaten Malang) ke 10 kelas model."""
    if not html_text or "<tr" not in html_text.lower():
        raise ScraperError("Struktur respons SISKAPERBAPO tidak memuat tabel harga yang valid.")

    all_rows: list[dict[str, Any]] = []
    by_normalized_name: dict[str, dict[str, Any]] = {}

    for tr_html in re.findall(r"<tr[^>]*>(.*?)</tr>", html_text, re.S | re.I):
        cells = [
            re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", cell))).strip()
            for cell in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr_html, re.S | re.I)
        ]
        if len(cells) < 5:
            continue

        raw_name = cells[1].lstrip("- ").strip()
        satuan = cells[2].strip().lower()
        if not raw_name or satuan != "kg":
            continue

        harga_kemarin = parse_rupiah_int(cells[3])
        harga_sekarang = parse_rupiah_int(cells[4])
        if harga_sekarang is None or harga_sekarang <= 0:
            continue

        perubahan_rp = (
            harga_sekarang - harga_kemarin
            if harga_kemarin is not None and harga_kemarin > 0
            else None
        )
        perubahan_persen = cells[6].strip() if len(cells) > 6 and cells[6].strip() else None
        if perubahan_persen is None and perubahan_rp is not None and harga_kemarin and harga_kemarin > 0:
            pct = (perubahan_rp / harga_kemarin) * 100.0
            perubahan_persen = f"{pct:.2f}%".replace(".", ",")

        row_data = {
            "commodity_id": f"siskaperbapo_{kabkota}:{_normalize_name(raw_name)}",
            "nama_komoditas": raw_name,
            "satuan": "kg",
            "harga_kemarin": harga_kemarin if (harga_kemarin and harga_kemarin > 0) else None,
            "harga_sekarang": harga_sekarang,
            "perubahan_rp": perubahan_rp,
            "perubahan_persen": perubahan_persen,
            "tanggal_data": tanggal_data,
        }
        all_rows.append(row_data)
        by_normalized_name[_normalize_name(raw_name)] = row_data

    if not all_rows:
        raise ScraperError(f"Tidak ada harga valid pada SISKAPERBAPO untuk tanggal {tanggal_data}.")

    waktu_pembaruan = now_wib().isoformat(timespec="seconds")
    wilayah_label = DEFAULT_WILAYAH_LABEL if kabkota == DEFAULT_SISKAPERBAPO_KABKOTA else kabkota
    pasar_label = DEFAULT_PASAR_LABEL

    mapped_commodities: dict[str, dict[str, Any]] = {}
    valid_mapped_count = 0

    for mapping in COMMODITY_MAPPINGS:
        candidates = [_normalize_name(a) for a in mapping.siskaperbapo_aliases]
        candidates.append(_normalize_name(mapping.label_tampilan))
        matched_row = next((by_normalized_name[c] for c in candidates if c in by_normalized_name), None)

        if matched_row is None:
            mapped_commodities[mapping.nama_kelas] = {
                "id_komoditas": f"siskaperbapo_{kabkota}:{mapping.nama_kelas}",
                "nama_kelas_model": mapping.nama_kelas,
                "label_tampilan": mapping.label_tampilan,
                "nama_komoditas_pihps": None,
                "harga_per_kg": None,
                "harga_kemarin": None,
                "perubahan_rp": None,
                "perubahan_persen": None,
                "satuan": "kg",
                "wilayah": wilayah_label,
                "pasar": pasar_label,
                "tanggal_data": tanggal_data,
                "waktu_pembaruan": waktu_pembaruan,
                "harga_tersedia": False,
                "keterangan": f"Komoditas belum tersedia pada SISKAPERBAPO {wilayah_label}.",
            }
            continue

        valid_mapped_count += 1
        mapped_commodities[mapping.nama_kelas] = {
            "id_komoditas": f"siskaperbapo_{kabkota}:{mapping.nama_kelas}",
            "nama_kelas_model": mapping.nama_kelas,
            "label_tampilan": mapping.label_tampilan,
            "nama_komoditas_pihps": matched_row["nama_komoditas"],
            "harga_per_kg": matched_row["harga_sekarang"],
            "harga_kemarin": matched_row["harga_kemarin"],
            "perubahan_rp": matched_row["perubahan_rp"],
            "perubahan_persen": matched_row["perubahan_persen"],
            "satuan": "kg",
            "wilayah": wilayah_label,
            "pasar": pasar_label,
            "tanggal_data": tanggal_data,
            "waktu_pembaruan": waktu_pembaruan,
            "harga_tersedia": True,
            "keterangan": None,
        }

    if valid_mapped_count == 0:
        raise ScraperError(
            f"Validasi gagal: tidak ada satupun komoditas penelitian dengan harga valid di SISKAPERBAPO ({tanggal_data})."
        )

    return {
        "sumber": SISKAPERBAPO_SOURCE_NAME,
        "url_sumber": SISKAPERBAPO_PAGE_URL,
        "province_id": province_id,
        "regency_id": regency_id,
        "price_type_id": price_type_id,
        "wilayah": wilayah_label,
        "pasar": pasar_label,
        "daftar_pasar": f"{pasar_label} ({wilayah_label})",
        "tanggal_data": tanggal_data,
        "waktu_pembaruan": waktu_pembaruan,
        "jumlah_komoditas_valid": valid_mapped_count,
        "komoditas": mapped_commodities,
        "semua_komoditas_sumber": all_rows,
    }


class PihpsScraperService:
    """Klien HTTP pengambilan harga pangan: SISKAPERBAPO (utama) dengan PIHPS Bank Indonesia sebagai cadangan."""

    def __init__(
        self,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        kabkota: str = DEFAULT_SISKAPERBAPO_KABKOTA,
    ) -> None:
        self.timeout = timeout
        self.kabkota = kabkota

    def fetch_siskaperbapo(
        self,
        tanggal: str | None = None,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ) -> tuple[str, str]:
        target_date_str = tanggal or today_wib_str()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", target_date_str):
            raise ValueError(f"Format tanggal harus YYYY-MM-DD, diterima: {target_date_str}")

        base_dt = date.fromisoformat(target_date_str)
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html, */*; q=0.01",
            "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
            "X-Requested-With": "XMLHttpRequest",
            "Origin": "https://siskaperbapo.jatimprov.go.id",
            "Referer": SISKAPERBAPO_PAGE_URL,
        }
        session = requests.Session()
        csrf_token: str | None = None
        try:
            init_resp = session.get(
                SISKAPERBAPO_PAGE_URL,
                headers={"User-Agent": headers["User-Agent"], "Accept": "text/html"},
                timeout=self.timeout,
            )
            init_resp.raise_for_status()
            m_csrf = re.search(
                r'name=["\']csrf_token["\'][^>]*value=["\']([^"\']+)["\']',
                init_resp.text,
                re.IGNORECASE,
            ) or re.search(
                r'value=["\']([^"\']+)["\'][^>]*name=["\']csrf_token["\']',
                init_resp.text,
                re.IGNORECASE,
            )
            if m_csrf:
                csrf_token = m_csrf.group(1).strip()
        except requests.RequestException as exc:
            raise ScraperError(f"Gagal inisialisasi sesi SISKAPERBAPO Jawa Timur: {exc}") from exc

        last_exc: Exception | None = None
        for offset in range(max(lookback_days, 1)):
            probe_date = (base_dt - timedelta(days=offset)).isoformat()
            form_data = {"tanggal": probe_date, "kabkota": self.kabkota, "pasar": ""}
            req_headers = dict(headers)
            if csrf_token:
                form_data["csrf_token"] = csrf_token
                req_headers["X-CSRF-TOKEN"] = csrf_token
            try:
                response = session.post(
                    SISKAPERBAPO_TABLE_URL,
                    data=form_data,
                    headers=req_headers,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                html = response.text
                # Pastikan setidaknya satu baris harga valid tersedia pada tanggal ini
                parse_siskaperbapo_html(html, tanggal_data=probe_date, kabkota=self.kabkota)
                return html, probe_date
            except (requests.RequestException, ScraperError) as exc:
                last_exc = exc
                continue
        raise ScraperError(f"Gagal mengakses SISKAPERBAPO Jawa Timur: {last_exc}")

    def fetch_grid(
        self,
        tanggal: str | None = None,
        province_id: int = DEFAULT_PROVINCE_ID,
        regency_id: int = DEFAULT_REGENCY_ID,
        price_type_id: int = DEFAULT_PRICE_TYPE_ID,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ) -> tuple[dict[str, Any], str]:
        target_date_str = tanggal or today_wib_str()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", target_date_str):
            raise ValueError(f"Format tanggal harus YYYY-MM-DD, diterima: {target_date_str}")

        end_dt = date.fromisoformat(target_date_str)
        start_dt = end_dt - timedelta(days=max(lookback_days, 1))

        params = {
            "price_type_id": price_type_id,
            "comcat_id": "",
            "province_id": province_id,
            "regency_id": regency_id,
            "market_id": "",
            "tipe_laporan": 1,
            "start_date": start_dt.isoformat(),
            "end_date": end_dt.isoformat(),
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; HargAIn-Service/1.0)",
            "X-Requested-With": "XMLHttpRequest",
            "Referer": PIHPS_PAGE_URL,
        }
        try:
            response = requests.get(
                PIHPS_GRID_URL,
                params=params,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ScraperError(f"Gagal mengakses PIHPS Bank Indonesia: {exc}") from exc

        return payload, target_date_str

    def scrape(
        self,
        tanggal: str | None = None,
        province_id: int = DEFAULT_PROVINCE_ID,
        regency_id: int = DEFAULT_REGENCY_ID,
        price_type_id: int = DEFAULT_PRICE_TYPE_ID,
    ) -> dict[str, Any]:
        primary_data: dict[str, Any] | None = None
        try:
            html, used_date = self.fetch_siskaperbapo(tanggal=tanggal)
            primary_data = parse_siskaperbapo_html(
                html,
                tanggal_data=used_date,
                kabkota=self.kabkota,
                province_id=province_id,
                regency_id=regency_id,
                price_type_id=price_type_id,
            )
        except ScraperError as exc:
            logger.warning("Sumber utama SISKAPERBAPO gagal, beralih ke cadangan PIHPS: %s", exc)

        if primary_data is None:
            payload, used_date = self.fetch_grid(
                tanggal=tanggal,
                province_id=province_id,
                regency_id=regency_id,
                price_type_id=price_type_id,
            )
            return parse_pihps_grid_payload(
                payload,
                requested_date=used_date,
                province_id=province_id,
                regency_id=regency_id,
                price_type_id=price_type_id,
            )

        missing_keys = [
            k for k, v in primary_data["komoditas"].items() if not v.get("harga_tersedia")
        ]
        if missing_keys:
            try:
                payload, pihps_date = self.fetch_grid(
                    tanggal=tanggal,
                    province_id=province_id,
                    regency_id=regency_id,
                    price_type_id=price_type_id,
                )
                backup_data = parse_pihps_grid_payload(
                    payload,
                    requested_date=pihps_date,
                    province_id=province_id,
                    regency_id=regency_id,
                    price_type_id=price_type_id,
                )
                filled = 0
                for key in missing_keys:
                    backup_item = backup_data["komoditas"].get(key)
                    if backup_item and backup_item.get("harga_tersedia"):
                        merged_item = dict(backup_item)
                        merged_item["wilayah"] = primary_data["wilayah"]
                        primary_data["komoditas"][key] = merged_item
                        filled += 1
                if filled > 0:
                    primary_data["jumlah_komoditas_valid"] = sum(
                        1 for v in primary_data["komoditas"].values() if v.get("harga_tersedia")
                    )
                    primary_data["sumber"] = f"{SISKAPERBAPO_SOURCE_NAME} (Cadangan: {PIHPS_SOURCE_NAME})"
            except ScraperError as exc:
                logger.warning("Cadangan PIHPS tidak dapat melengkapi komoditas tersisa: %s", exc)

        return primary_data
