#!/usr/bin/env python3
"""
천리안위성 2A호 Level 1B NetCDF 파일 읽기 및 전처리 (개선 버전)

- 기상청 공식 예시(sample_code2)의 DQF/bitmask 규칙을 그대로 반영
- 채널명은 내부적으로 소문자(sw038, ir112, vi006, vi008, nr013 ...)로 통일
- DQF==2(out of scan), DQF==3(error) 픽셀은 물리값 변환 후 NaN 처리하여
  기본도/주변영역 통계량 계산을 오염시키지 않도록 함
- 파일명에서 채널 추출 로직(CHANNEL_PATTERNS) 보강
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import netCDF4 as nc

warnings.filterwarnings("ignore")


def latlon_from_lincol_geos(resolution_km: float, line: np.ndarray, column: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """GK2A GEOS projection → lat/lon (공식 예시 코드 기반)"""
    degtorad = np.pi / 180.0

    if resolution_km == 0.5:
        COFF, CFAC = 11000.5, 8.170135561335742e7
        LOFF, LFAC = 11000.5, 8.170135561335742e7
    elif resolution_km == 1.0:
        COFF, CFAC = 5500.5, 4.0850677806678705e7
        LOFF, LFAC = 5500.5, 4.0850677806678705e7
    else:  # 2.0 km
        COFF, CFAC = 2750.5, 2.0425338903339352e7
        LOFF, LFAC = 2750.5, 2.0425338903339352e7

    sub_lon = 128.2 * degtorad

    x = degtorad * ((column - COFF) * 2**16 / CFAC)
    y = degtorad * ((line - LOFF) * 2**16 / LFAC)

    Sd = np.sqrt(
        (42164.0 * np.cos(x) * np.cos(y)) ** 2
        - (np.cos(y) ** 2 + 1.006739501 * np.sin(y) ** 2) * 1737122264
    )
    Sn = (42164.0 * np.cos(x) * np.cos(y) - Sd) / (np.cos(y) ** 2 + 1.006739501 * np.sin(y) ** 2)

    S1 = 42164.0 - Sn * np.cos(x) * np.cos(y)
    S2 = Sn * np.sin(x) * np.cos(y)
    S3 = -Sn * np.sin(y)

    Sxy = np.sqrt(S1**2 + S2**2)

    lon = (np.arctan2(S2, S1) + sub_lon) / degtorad
    lat = np.arctan(1.006739501 * S3 / Sxy) / degtorad

    return lat.astype(np.float32), lon.astype(np.float32)


@dataclass
class L1BReadResult:
    channel: str
    data: np.ndarray            # physical values (BT or albedo)
    valid: np.ndarray           # True where DQF in {0,1}
    dqf: np.ndarray             # 0..3
    lat: Optional[np.ndarray]
    lon: Optional[np.ndarray]
    time: Optional[str]
    metadata: Dict
    filename: str


class GK2AReader:
    """천리안위성 2A호 L1B 자료 읽기"""

    CONVERSION_TABLE_DIR = Path("./conversion_table")

    # 파일명 기반 채널 추출(안전하게 넓게 매칭)
    CHANNEL_PATTERNS: Dict[str, str] = {
        r"vi004": "vi004",
        r"vi005": "vi005",
        r"vi006": "vi006",
        r"vi008": "vi008",
        r"nr013": "nr013",
        r"nr016": "nr016",
        r"sw038": "sw038",
        r"wv063": "wv063",
        r"wv069": "wv069",
        r"wv073": "wv073",
        r"ir087": "ir087",
        r"ir096": "ir096",
        r"ir105": "ir105",
        r"ir112": "ir112",
        r"ir123": "ir123",
        r"ir133": "ir133",
    }

    def __init__(self, conversion_table_dir: Optional[Path] = None):
        if conversion_table_dir is not None:
            self.CONVERSION_TABLE_DIR = conversion_table_dir

        # lat/lon 캐시(해상도별 1회 계산)
        self._latlon_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _normalize_channel(ch: str) -> str:
        return str(ch).strip().lower()

    def _extract_channel_from_filename(self, filename: str) -> Optional[str]:
        fname = filename.lower()
        for pattern, ch in self.CHANNEL_PATTERNS.items():
            if re.search(pattern, fname):
                return ch
        return None

    def read_l1b_file(
        self,
        nc_file: Path,
        apply_dqf: bool = True,
        convert_to_physical: bool = True,
        compute_latlon: bool = True,
    ) -> Optional[L1BReadResult]:
        """L1B NetCDF 파일 읽기"""
        try:
            with nc.Dataset(nc_file, "r") as ds:
                metadata = self._read_metadata(ds)

                # 채널명 추출 (우선순위: 변수 속성 channel_name → 글로벌 속성 → 파일명)
                channel = None
                if "image_pixel_values" in ds.variables:
                    var = ds.variables["image_pixel_values"]
                    if "channel_name" in var.ncattrs():
                        channel = var.getncattr("channel_name")
                if channel is None:
                    for attr_name in ("channel_name", "channel", "band_id", "band_name"):
                        if attr_name in metadata:
                            channel = metadata[attr_name]
                            break
                if channel is None:
                    channel = self._extract_channel_from_filename(nc_file.name)

                if channel is None:
                    channel = "unknown"
                channel = self._normalize_channel(channel)

                if "image_pixel_values" not in ds.variables:
                    print(f"[ERROR] {nc_file.name}: image_pixel_values 변수가 없습니다.")
                    return None

                ipixel = ds.variables["image_pixel_values"][:].astype(np.uint16)

                dqf = ((ipixel & 0b1100000000000000) >> 14).astype(np.uint8)
                valid = (dqf == 0) | (dqf == 1)

                # 공식 예시: error 픽셀(>49151)은 0으로 세팅
                if apply_dqf:
                    ipixel = ipixel.copy()
                    ipixel[ipixel > 49151] = 0

                count = self._apply_bit_mask(ipixel, channel).astype(np.int32)

                if convert_to_physical:
                    data = self._convert_to_physical(count, channel)
                else:
                    data = count.astype(np.float32)

                # DQF==2/3은 물리값을 NaN 처리하여 통계/필터 오염 방지
                data = data.astype(np.float32)
                data[~valid] = np.nan

                lat, lon = None, None
                if compute_latlon:
                    lat, lon = self._calculate_latlon(ds, metadata)

                return L1BReadResult(
                    channel=channel,
                    data=data,
                    valid=valid,
                    dqf=dqf,
                    lat=lat,
                    lon=lon,
                    time=metadata.get("observation_start_time"),
                    metadata=metadata,
                    filename=nc_file.name,
                )

        except Exception as e:
            print(f"[ERROR] {nc_file.name} 읽기 실패: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _read_metadata(self, ds: nc.Dataset) -> Dict:
        metadata: Dict = {}
        for attr in ds.ncattrs():
            metadata[attr] = getattr(ds, attr)

        # image_pixel_values variable attrs도 함께 저장
        if "image_pixel_values" in ds.variables:
            var = ds.variables["image_pixel_values"]
            for attr in var.ncattrs():
                metadata[f"var_{attr}"] = getattr(var, attr)
        return metadata

    def _apply_bit_mask(self, pixel_values: np.ndarray, channel: str) -> np.ndarray:
        """
        채널별 bit mask 적용 (공식 예시 sample_code2의 규칙)
        - vi004, vi005, nr016: 11 bits
        - vi006, nr013, wv063: 12 bits
        - sw038: 14 bits
        - others: 13 bits
        """
        ch = self._normalize_channel(channel)

        if ch in ("vi004", "vi005", "nr016"):
            mask = 0b0000011111111111  # 11bit
        elif ch in ("vi006", "nr013", "wv063"):
            mask = 0b0000111111111111  # 12bit
        elif ch == "sw038":
            mask = 0b0011111111111111  # 14bit
        else:
            mask = 0b0001111111111111  # 13bit (default)

        return np.bitwise_and(pixel_values, mask)

    def _convert_to_physical(self, count: np.ndarray, channel: str) -> np.ndarray:
        """픽셀 count를 물리값(BT/Albedo)으로 변환"""
        ch = self._normalize_channel(channel)
        if ch.startswith("vi") or ch.startswith("nr"):
            ct_file = self.CONVERSION_TABLE_DIR / f"{ch}_con_alb.txt"
        else:
            ct_file = self.CONVERSION_TABLE_DIR / f"{ch}_con_bt.txt"

        if not ct_file.exists():
            # 변환 테이블이 없으면 DN 그대로 (하지만 산불탐지 임계값은 BT 기준이므로 경고)
            print(f"  ⚠️ conversion table 없음: {ct_file.name} (DN 반환)")
            return count.astype(np.float32)

        conversion_table = np.loadtxt(ct_file, dtype=np.float32)
        idx = np.clip(count, 0, len(conversion_table) - 1)
        return conversion_table[idx].astype(np.float32)

    def _calculate_latlon(self, ds: nc.Dataset, metadata: Dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """GK2A GEOS projection → lat/lon (공식 sample_code2 기반)"""
        n_cols = metadata.get("number_of_columns")
        n_lines = metadata.get("number_of_lines")

        if n_cols is None or n_lines is None:
            return None, None

        key = (int(n_lines), int(n_cols))
        if key in self._latlon_cache:
            return self._latlon_cache[key]

        # 해상도 판별 (column 수 기준; 경험적으로 0.5km≈22000, 1km≈11000)
        if n_cols >= 22000:
            resolution = 0.5
        elif n_cols >= 11000:
            resolution = 1.0
        else:
            resolution = 2.0

        cols = np.arange(n_cols, dtype=np.float32)
        lines = np.arange(n_lines, dtype=np.float32)
        col_grid, line_grid = np.meshgrid(cols, lines)

        lat, lon = latlon_from_lincol_geos(resolution, line_grid, col_grid)
        self._latlon_cache[key] = (lat, lon)
        return lat, lon


def batch_read_channels(
    file_dict: Dict[str, Path],
    conversion_table_dir: Optional[Path] = None,
    compute_latlon: bool = True,
) -> Dict[str, np.ndarray]:
    """
    여러 채널 파일을 한번에 읽기

    Returns keys:
      - channel data: 'sw038','ir112','vi006','vi008','nr013',...
      - valid mask:  'valid_sw038','valid_ir112',...
      - 'lat','lon' from the first successfully read file (if compute_latlon)
      - 'metadata' from the first successfully read file
    """
    reader = GK2AReader(conversion_table_dir=conversion_table_dir)

    result: Dict[str, np.ndarray] = {}
    metadata = None

    for _key, nc_file in file_dict.items():
        print(f"\n읽는 중: {Path(nc_file).name}")
        rr = reader.read_l1b_file(Path(nc_file), compute_latlon=compute_latlon)
        if rr is None:
            continue

        ch = rr.channel  # already lower-case
        result[ch] = rr.data
        result[f"valid_{ch}"] = rr.valid.astype(bool)

        if metadata is None:
            metadata = rr.metadata
            if rr.lat is not None and rr.lon is not None:
                result["lat"] = rr.lat
                result["lon"] = rr.lon

    if "sw038" in result and "ir112" in result:
        result["btd"] = result["sw038"] - result["ir112"]
        finite = np.isfinite(result["btd"])
        if np.any(finite):
            print(f"\nBTD 계산 완료 (range: {np.nanmin(result['btd']):.2f} ~ {np.nanmax(result['btd']):.2f})")

    result["metadata"] = metadata
    return result


if __name__ == "__main__":
    # 간단 점검: conversion_table 존재 여부
    required = [
        GK2AReader.CONVERSION_TABLE_DIR / "sw038_con_bt.txt",
        GK2AReader.CONVERSION_TABLE_DIR / "ir112_con_bt.txt",
        GK2AReader.CONVERSION_TABLE_DIR / "vi006_con_alb.txt",
        GK2AReader.CONVERSION_TABLE_DIR / "vi008_con_alb.txt",
        GK2AReader.CONVERSION_TABLE_DIR / "nr013_con_alb.txt",
    ]

    missing = [p for p in required if not p.exists()]
    if missing:
        print("[ERROR] conversion_table이 없습니다. 아래 파일을 먼저 생성하세요:")
        for p in missing:
            print(f"  - {p}")
        print("\n다음 스크립트로 생성할 수 있습니다:")
        print("  python c1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table")
        raise SystemExit(1)

    print("✅ conversion_table 확인 완료")
