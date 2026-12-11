"""Layanan web scraping dan parsing tabel harga SISKAPERBAPO Jawa Timur."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import requests
from bs4 import BeautifulSoup

from app.core.config import (
    COMMODITY_MAPPINGS,
    DEFAULT_KABKOTA_CODE,
    DEFAULT_PASAR_CODE,
    DEFAULT_PASAR_LABEL,
    DEFAULT_WILAYAH_LABEL,
    REQUEST_TIMEOUT_SECONDS,
    SISKAPERBAPO_PAGE_URL,
    SISKAPERBAPO_TABLE_URL,
    WIB_TZ,
)


class ScraperError(RuntimeError):
    """Kesalahan saat mengambil atau mem-parsing data dari SISKAPERBAPO."""


def now_wib() -> datetime:
    return datetime.now(WIB_TZ)


def today_wib_str() -> str:
    return now_wib().strftime("%Y-%m-%d")


def _normalize_name(text: str) -> str:
    cleaned = re.sub(r"^\s*-\s*", "", text or "")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def parse_rupiah_int(raw_text: str) -> int | None:
    """Konversi format angka Indonesia (mis. '137.600', '-1.200') ke integer."""
    if not raw_text:
        return None
    text = raw_text.strip()
    if not text or text in {"-", "N/A"}:
        return None
    negative = text.startswith("-")
    digits = re.sub(r"[^\d]", "", text)
    if not digits:
        return None
    value = int(digits)
    return -value if negative else value


def parse_siskaperbapo_html(
    html: str,
    requested_date: str,
    kabkota: str = DEFAULT_KABKOTA_CODE,
    pasar: str = DEFAULT_PASAR_CODE,
) -> dict[str, Any]:
    """Parse HTML tabel dari endpoint tabel.nodesign dan petakan ke 10 kelas model."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise ScraperError("Struktur HTML SISKAPERBAPO berubah: elemen <table> tidak ditemukan.")

    header_el = soup.find("h3", class_="page-header")
    header_text = header_el.get_text(" ", strip=True) if header_el else ""
    date_match = re.search(r"(\d{4}-\d{2}-\d{2})", header_text)
    tanggal_data = date_match.group(1) if date_match else requested_date

    pasar_el = soup.find("div", class_="pasar")
    daftar_pasar = None
    if pasar_el:
        raw_pasar = pasar_el.get_text(" ", strip=True)
        daftar_pasar = re.sub(r"^Pasar\s*:\s*", "", raw_pasar, flags=re.IGNORECASE).strip()

    all_rows: list[dict[str, Any]] = []
    by_normalized_name: dict[str, dict[str, Any]] = {}

    for tr in table.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) < 5:
            continue

        name_cell = tds[1]
        tooltip_span = name_cell.find(attrs={"data-commodity-id": True})
        commodity_id = str(tooltip_span["data-commodity-id"]) if tooltip_span else None

        raw_name = name_cell.get_text(" ", strip=True)
        clean_name = re.sub(r"^\s*-\s*", "", raw_name).strip()
        satuan = tds[2].get_text(" ", strip=True)
        harga_kemarin = parse_rupiah_int(tds[3].get_text(" ", strip=True))
        harga_sekarang = parse_rupiah_int(tds[4].get_text(" ", strip=True))
        perubahan_rp = parse_rupiah_int(tds[5].get_text(" ", strip=True)) if len(tds) > 5 else None
        perubahan_persen = tds[6].get_text(" ", strip=True) if len(tds) > 6 else None

        if not clean_name or not satuan:
            continue

        row_data = {
            "commodity_id": commodity_id,
            "nama_komoditas": clean_name,
            "satuan": satuan.lower(),
            "harga_kemarin": harga_kemarin,
            "harga_sekarang": harga_sekarang,
            "perubahan_rp": perubahan_rp,
            "perubahan_persen": perubahan_persen or None,
        }
        all_rows.append(row_data)
        by_normalized_name[_normalize_name(clean_name)] = row_data

    if not all_rows:
        raise ScraperError(
            "Tidak ada baris komoditas valid yang berhasil diekstrak dari SISKAPERBAPO."
        )

    waktu_pembaruan = now_wib().isoformat(timespec="seconds")
    wilayah_label = DEFAULT_WILAYAH_LABEL if kabkota == DEFAULT_KABKOTA_CODE else kabkota
    pasar_label = DEFAULT_PASAR_LABEL if pasar == "" else pasar

    mapped_commodities: dict[str, dict[str, Any]] = {}
    valid_mapped_count = 0

    for mapping in COMMODITY_MAPPINGS:
        candidates: list[str] = []
        if mapping.nama_siskaperbapo:
            candidates.append(_normalize_name(mapping.nama_siskaperbapo))
        candidates.extend(_normalize_name(alias) for alias in mapping.siskaperbapo_aliases)

        matched_row = next((by_normalized_name[c] for c in candidates if c in by_normalized_name), None)

        if matched_row is None:
            mapped_commodities[mapping.nama_kelas] = {
                "id_komoditas": f"{kabkota}:{mapping.nama_kelas}",
                "nama_kelas_model": mapping.nama_kelas,
                "label_tampilan": mapping.label_tampilan,
                "nama_komoditas_sumber": None,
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
                "keterangan": "Komoditas belum tersedia pada data SISKAPERBAPO Kabupaten Malang.",
            }
            continue

        harga_sekarang = matched_row["harga_sekarang"]
        satuan = matched_row["satuan"]
        is_valid_price = harga_sekarang is not None and harga_sekarang > 0 and satuan == "kg"

        if is_valid_price:
            valid_mapped_count += 1
            keterangan = None
        elif satuan != "kg":
            keterangan = f"Satuan sumber bukan kg ({satuan}); tidak digunakan untuk estimasi per kg."
        else:
            keterangan = "Harga pada sumber tidak valid atau bernilai nol."

        mapped_commodities[mapping.nama_kelas] = {
            "id_komoditas": f"{kabkota}:{matched_row['commodity_id'] or mapping.nama_kelas}",
            "nama_kelas_model": mapping.nama_kelas,
            "label_tampilan": mapping.label_tampilan,
            "nama_komoditas_sumber": matched_row["nama_komoditas"],
            "harga_per_kg": harga_sekarang if is_valid_price else None,
            "harga_kemarin": matched_row["harga_kemarin"],
            "perubahan_rp": matched_row["perubahan_rp"],
            "perubahan_persen": matched_row["perubahan_persen"],
            "satuan": satuan,
            "wilayah": wilayah_label,
            "pasar": pasar_label,
            "tanggal_data": tanggal_data,
            "waktu_pembaruan": waktu_pembaruan,
            "harga_tersedia": is_valid_price,
            "keterangan": keterangan,
        }

    if valid_mapped_count == 0:
        raise ScraperError(
            "Validasi gagal: tidak ada satupun komoditas penelitian yang memiliki harga valid."
        )

    return {
        "sumber": "SISKAPERBAPO Jawa Timur",
        "url_sumber": SISKAPERBAPO_PAGE_URL,
        "kabkota": kabkota,
        "wilayah": wilayah_label,
        "pasar_kode": pasar,
        "pasar": pasar_label,
        "daftar_pasar": daftar_pasar,
        "tanggal_data": tanggal_data,
        "waktu_pembaruan": waktu_pembaruan,
        "jumlah_komoditas_valid": valid_mapped_count,
        "komoditas": mapped_commodities,
        "semua_komoditas_sumber": all_rows,
    }


class SiskaperbapoScraperService:
    """Klien HTTP untuk mengambil dan mem-parsing tabel harga SISKAPERBAPO."""

    def __init__(self, timeout: float = REQUEST_TIMEOUT_SECONDS) -> None:
        self.timeout = timeout

    def fetch_html(
        self,
        tanggal: str | None = None,
        kabkota: str = DEFAULT_KABKOTA_CODE,
        pasar: str = DEFAULT_PASAR_CODE,
    ) -> tuple[str, str]:
        target_date = tanggal or today_wib_str()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", target_date):
            raise ValueError(f"Format tanggal harus YYYY-MM-DD, diterima: {target_date}")

        payload = {
            "tanggal": target_date,
            "kabkota": kabkota,
            "pasar": pasar,
        }
        headers = {
            "User-Agent": "HargAIn-Service/1.0 (+https://siskaperbapo.jatimprov.go.id)",
            "Content-Type": "application/x-www-form-urlencoded",
            "X-Requested-With": "XMLHttpRequest",
            "Referer": SISKAPERBAPO_PAGE_URL,
        }
        try:
            response = requests.post(
                SISKAPERBAPO_TABLE_URL,
                data=payload,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ScraperError(f"Gagal mengakses SISKAPERBAPO: {exc}") from exc

        return response.text, target_date

    def scrape(
        self,
        tanggal: str | None = None,
        kabkota: str = DEFAULT_KABKOTA_CODE,
        pasar: str = DEFAULT_PASAR_CODE,
    ) -> dict[str, Any]:
        html, used_date = self.fetch_html(tanggal=tanggal, kabkota=kabkota, pasar=pasar)
        return parse_siskaperbapo_html(html, requested_date=used_date, kabkota=kabkota, pasar=pasar)
