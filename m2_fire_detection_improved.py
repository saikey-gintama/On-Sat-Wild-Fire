#!/usr/bin/env python3
"""
천리안위성 2A호 산불탐지 알고리즘 (ATBD 기반, 관측자료-only 모드)

이 버전은 다음을 '빠짐 없이' 구현합니다.
  1) 온도/지수 기본도 생성: 중앙값 필터 half-size=7 → 15×15 (ATBD nml_base_med_filt_size=7 해석)
  2) 태양 천정각(SZA) 고려: 픽셀 단위 day/night(SZA<85°) 분기
  3) Context Test: α β γ τ + RMSD(채널-기본도, ΔT-기본도) 사용
  4) NDVI/NBR 기반 도심/나대지/해안 오탐 제거: Pf≥10% 조건 + 1차/2차 테스트
  5) 2분 전 프레임 안정성(stability): 이전 프레임 3×3 내 연속 관측 화소만 최종 인정

주의:
  - cloud_mask/land_mask가 없으면(또는 품질이 낮으면) 오탐이 늘 수 있습니다.
  - 본 코드는 "임계값 수치"를 ATBD 값과 동일하게 고정합니다.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

try:
    from scipy.ndimage import generic_filter  # type: ignore
except Exception:
    generic_filter = None

EPS = 1e-6


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def solar_zenith_angle_deg(obs_time_utc: datetime, lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """
    SZA 계산(벡터화). day/night (85°) 분기에 충분한 정확도의 NOAA 근사식.
    """
    dt = _to_utc(obs_time_utc)
    doy = dt.timetuple().tm_yday
    hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

    gamma = 2.0 * np.pi / 365.0 * (doy - 1 + (hour - 12.0) / 24.0)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )

    time_offset = eqtime + 4.0 * lon_deg
    tst = hour * 60.0 + time_offset
    tst = np.mod(tst, 1440.0)

    ha_deg = np.where(tst / 4.0 < 0, tst / 4.0 + 180.0, tst / 4.0 - 180.0)
    ha = np.deg2rad(ha_deg)

    lat = np.deg2rad(lat_deg)
    cos_zenith = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    sza = np.rad2deg(np.arccos(cos_zenith))
    return sza.astype(np.float32)


def _nanmedian_filter(arr: np.ndarray, radius: int) -> np.ndarray:
    """NaN 무시 중앙값 필터. window = (2*radius+1)^2"""
    size = 2 * radius + 1
    if generic_filter is None:
        from numpy.lib.stride_tricks import sliding_window_view
        pad = radius
        padded = np.pad(arr, pad_width=pad, mode="edge")
        win = sliding_window_view(padded, (size, size))
        out = np.nanmedian(win, axis=(-2, -1))
        return out.astype(np.float32)

    def f(x: np.ndarray) -> float:
        v = np.nanmedian(x)
        return float(v) if np.isfinite(v) else np.nan

    out = generic_filter(arr, f, size=(size, size), mode="nearest")
    return out.astype(np.float32)


def _window_bounds(i: int, j: int, half: int, H: int, W: int) -> Tuple[int, int, int, int]:
    i0 = max(0, i - half)
    i1 = min(H, i + half + 1)
    j0 = max(0, j - half)
    j1 = min(W, j + half + 1)
    return i0, i1, j0, j1


def _outer_ring_mask(win_h: int, win_w: int, inner_half: int, outer_half: int, ci: int, cj: int) -> np.ndarray:
    yy, xx = np.ogrid[:win_h, :win_w]
    outer = (np.abs(yy - ci) <= outer_half) & (np.abs(xx - cj) <= outer_half)
    inner = (np.abs(yy - ci) <= inner_half) & (np.abs(xx - cj) <= inner_half)
    return outer & (~inner)


@dataclass
class Thresholds:
    sza_day_night: float = 85.0

    abs_fire_night: float = 320.0
    abs_fire_day: float = 350.0

    pot_fire_swir_diff: float = 2.0
    pot_fire_btd_diff: float = 2.0
    pot_fire_nir_ref: float = 0.35

    night_alpha: float = 2.0
    night_beta: float = 4.0
    night_gamma: float = 2.0
    night_tau: float = 2.0

    day_alpha: float = 2.5
    day_beta: float = 6.3  # ATBD 값(6.3)
    day_gamma: float = 4.0
    day_tau: float = 2.5

    cloud_rejection_ratio: float = 0.1  # Pc > 0.1

    urban_rejection_ratio: float = 0.1  # Pf >= 0.1
    urban_first_alpha: float = 12.5
    urban_first_beta: float = 15.5
    urban_second_ndvi: float = -3.0
    urban_second_nbr: float = -2.0

    initial_window: int = 7
    max_window: int = 15
    min_valid_pixels: int = 8
    min_valid_ratio: float = 0.25

    base_med_radius: int = 7  # half-size=7 => 15x15

    stability_half: int = 1  # 3x3


class ImprovedFireDetector:
    """ATBD 기반 산불탐지"""

    THRESHOLDS = Thresholds()

    def __init__(self, median_filter_size: int = 7, enable_topo_correction: bool = False):
        # median_filter_size는 "half-size"로 해석(7 => 15x15)
        self.median_filter_size = int(median_filter_size)
        self.enable_topo_correction = bool(enable_topo_correction)

    @staticmethod
    def compute_sza(obs_time_utc: datetime, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        return solar_zenith_angle_deg(obs_time_utc, lat, lon)

    def detect_fire(
        self,
        swir_bt: np.ndarray,
        tir_bt: np.ndarray,
        vis_ref: Optional[np.ndarray] = None,
        nir_ref: Optional[np.ndarray] = None,
        swir_ref: Optional[np.ndarray] = None,
        sza: Optional[np.ndarray] = None,
        cloud_mask: Optional[np.ndarray] = None,
        land_mask: Optional[np.ndarray] = None,
        dem: Optional[np.ndarray] = None,
        prev_fire_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Returns dict keys (기존 코드 호환 + 추가):
          - fire_mask: 최종(=stability 적용) 산불 마스크
          - fire_mask_raw: stability 적용 전 최종 산불 마스크
          - stability_flag: raw 중에서 stability로 제거된 화소
          - abs_fire, pot_fire, context_fire, rejected_cloud, rejected_urban
          - btd, swir_base, btd_base, is_day (bool array), sza
        """
        th = self.THRESHOLDS
        assert swir_bt.shape == tir_bt.shape, "swir_bt와 tir_bt 크기가 다릅니다."

        H, W = swir_bt.shape
        swir_bt = swir_bt.astype(np.float32)
        tir_bt = tir_bt.astype(np.float32)

        if cloud_mask is None:
            cloud_mask = np.zeros((H, W), dtype=bool)
        else:
            cloud_mask = cloud_mask.astype(bool)

        if land_mask is None:
            land_mask = np.ones((H, W), dtype=bool)
        else:
            land_mask = land_mask.astype(bool)

        # 유효성: NaN/Inf 제외
        valid = np.isfinite(swir_bt) & np.isfinite(tir_bt) & land_mask & (~cloud_mask)

        # SZA 기반 day/night (픽셀 단위)
        if sza is None:
            is_day = np.ones((H, W), dtype=bool)
            sza_out = np.full((H, W), np.nan, dtype=np.float32)
        else:
            sza_out = sza.astype(np.float32)
            is_day = sza_out < th.sza_day_night

        # BTD
        btd = (swir_bt - tir_bt).astype(np.float32)

        # (선택) 고도영향 저감: 여기서는 비활성(ATBD full 구현은 별도)
        # enable_topo_correction가 True라도 dem이 없으면 스킵
        if self.enable_topo_correction and dem is not None:
            # 단순 예시 보정(정식 ATBD 2.4.3은 별도)
            lapse_rate = 0.0065  # K/m
            swir_bt = swir_bt - (dem.astype(np.float32) - 100.0) * lapse_rate
            tir_bt = tir_bt - (dem.astype(np.float32) - 100.0) * lapse_rate
            btd = swir_bt - tir_bt

        # ===== 기본도(중앙값 필터) =====
        swir_base = self._create_base_plane(swir_bt, ~valid)  # invalid를 mask로 전달
        btd_base = self._create_base_plane(btd, ~valid)

        # ===== Step 1: Absolute fire =====
        abs_fire = ((~is_day) & (swir_bt >= th.abs_fire_night) | (is_day & (swir_bt >= th.abs_fire_day))) & valid

        # ===== Step 2: Potential fire =====
        pot_fire = self._potential_fire_test(
            swir_bt, btd, swir_base, btd_base, nir_ref, is_day, valid
        )

        # ===== Step 3: Context test (exclude pot_fire from neighborhood stats) =====
        context_fire = self._context_test(
            swir_bt, btd, swir_base, btd_base,
            pot_fire, is_day, valid
        )

        fire_preliminary = abs_fire | context_fire

        # ===== Step 4: Cloud rejection =====
        rejected_cloud = self._cloud_rejection_test(
            swir_bt, btd, swir_base, btd_base,
            fire_preliminary, pot_fire, is_day,
            cloud_mask, land_mask
        )
        fire_after_cloud = fire_preliminary & (~rejected_cloud)

        # ===== Step 5: Urban/Baresoil/Coastal rejection (daytime only) =====
        rejected_urban = np.zeros((H, W), dtype=bool)
        if np.any(is_day) and (vis_ref is not None) and (nir_ref is not None):
            rejected_urban = self._urban_rejection_test(
                swir_bt, btd, swir_base, btd_base,
                vis_ref.astype(np.float32),
                nir_ref.astype(np.float32),
                None if swir_ref is None else swir_ref.astype(np.float32),
                fire_after_cloud, pot_fire, is_day,
                cloud_mask, land_mask
            )

        fire_mask_raw = fire_after_cloud & (~rejected_urban) & valid

        # ===== Step 6: Stability test (2-min) =====
        fire_mask = np.zeros_like(fire_mask_raw, dtype=bool)
        stability_flag = np.zeros_like(fire_mask_raw, dtype=bool)

        if prev_fire_mask is not None:
            prev = prev_fire_mask.astype(bool)
            fire_mask = self._stability_filter(fire_mask_raw, prev)
            stability_flag = fire_mask_raw & (~fire_mask)
        else:
            # 이전 프레임이 없으면 "최종 인정"은 하지 않음(요구사항: 연속관측만 인정)
            fire_mask = np.zeros_like(fire_mask_raw, dtype=bool)
            stability_flag = fire_mask_raw.copy()

        return {
            "fire_mask": fire_mask.astype(np.uint8),
            "fire_mask_raw": fire_mask_raw.astype(np.uint8),
            "stability_flag": stability_flag.astype(np.uint8),
            "abs_fire": abs_fire.astype(np.uint8),
            "pot_fire": pot_fire.astype(np.uint8),
            "context_fire": context_fire.astype(np.uint8),
            "rejected_cloud": rejected_cloud.astype(np.uint8),
            "rejected_urban": rejected_urban.astype(np.uint8),
            "btd": btd,
            "swir_base": swir_base,
            "btd_base": btd_base,
            "is_day": is_day.astype(np.uint8),
            "sza": sza_out,
            "n_abs_fire": int(np.sum(abs_fire)),
            "n_pot_fire": int(np.sum(pot_fire)),
            "n_context_fire": int(np.sum(context_fire)),
            "n_rejected_cloud": int(np.sum(rejected_cloud)),
            "n_rejected_urban": int(np.sum(rejected_urban)),
            "n_raw_fire": int(np.sum(fire_mask_raw)),
            "n_final_fire": int(np.sum(fire_mask)),
            "n_unstable_fire": int(np.sum(stability_flag)),
        }

    def _create_base_plane(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """기본도 생성: NaN 무시 중앙값 필터, half-size=self.median_filter_size"""
        data_masked = data.copy().astype(np.float32)
        data_masked[mask.astype(bool)] = np.nan
        base = _nanmedian_filter(data_masked, radius=self.median_filter_size)

        # 모든 NaN인 위치가 있으면 전역 중앙값으로 대체
        if np.any(~np.isfinite(base)):
            gmed = np.nanmedian(data_masked)
            base = np.where(np.isfinite(base), base, gmed).astype(np.float32)
        return base

    def _potential_fire_test(
        self,
        swir_bt: np.ndarray,
        btd: np.ndarray,
        swir_base: np.ndarray,
        btd_base: np.ndarray,
        nir_ref: Optional[np.ndarray],
        is_day: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        th = self.THRESHOLDS
        cond1 = (swir_bt - swir_base) >= th.pot_fire_swir_diff
        cond2 = (btd - btd_base) >= th.pot_fire_btd_diff
        pot = cond1 & cond2 & valid

        if nir_ref is None:
            # 주간 조건(ρ0.86<=0.35)을 적용할 수 없으므로, 주간 후보는 보수적으로 제거
            pot = pot & (~is_day)
        else:
            nir = nir_ref.astype(np.float32)
            cond3 = nir <= th.pot_fire_nir_ref
            pot = pot & ((~is_day) | cond3)

        return pot

    def _context_test(
        self,
        swir_bt: np.ndarray,
        btd: np.ndarray,
        swir_base: np.ndarray,
        btd_base: np.ndarray,
        pot_fire: np.ndarray,
        is_day: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        th = self.THRESHOLDS
        out = np.zeros_like(pot_fire, dtype=bool)

        # neighborhood stats에서 pot_fire는 제외(ATBD)
        exclude = pot_fire.copy()

        ys, xs = np.where(pot_fire)
        for i, j in zip(ys.tolist(), xs.tolist()):
            stats = self._get_context_statistics(
                swir_bt, btd, swir_base, btd_base,
                i, j,
                valid_mask=valid,
                exclude_mask=exclude,
                window_size=th.initial_window,
                expand=True,
            )
            if stats is None:
                continue

            swir_med, swir_rmsd = stats["swir"]
            btd_med, btd_rmsd = stats["btd"]

            if bool(is_day[i, j]):
                alpha, beta, gamma, tau = th.day_alpha, th.day_beta, th.day_gamma, th.day_tau
            else:
                alpha, beta, gamma, tau = th.night_alpha, th.night_beta, th.night_gamma, th.night_tau

            if (swir_rmsd <= 0) or (btd_rmsd <= 0):
                continue

            v1 = (swir_bt[i, j] - swir_med) / (swir_rmsd + EPS)
            v2 = (btd[i, j] - btd_med) / (btd_rmsd + EPS)
            v3 = (swir_bt[i, j] - swir_med)
            v4 = (btd[i, j] - btd_med)

            if (v1 > alpha) and (v2 > beta) and (v3 > gamma) and (v4 > tau):
                out[i, j] = True

        return out

    def _get_context_statistics(
        self,
        swir_bt: np.ndarray,
        btd: np.ndarray,
        swir_base: np.ndarray,
        btd_base: np.ndarray,
        i: int,
        j: int,
        valid_mask: np.ndarray,
        exclude_mask: np.ndarray,
        window_size: int = 7,
        expand: bool = True,
    ) -> Optional[Dict]:
        """주변영역 통계량(중앙값, RMSD) + 확장 로직"""
        th = self.THRESHOLDS
        H, W = swir_bt.shape

        for win in range(window_size, th.max_window + 1, 2):
            half = win // 2
            i0, i1, j0, j1 = _window_bounds(i, j, half, H, W)

            # 중심 제외 마스크
            mask_win = np.ones((i1 - i0, j1 - j0), dtype=bool)
            ci, cj = i - i0, j - j0
            if 0 <= ci < mask_win.shape[0] and 0 <= cj < mask_win.shape[1]:
                mask_win[ci, cj] = False

            valid_win = valid_mask[i0:i1, j0:j1] & mask_win & (~exclude_mask[i0:i1, j0:j1])

            n_valid = int(np.count_nonzero(valid_win))
            total = int(mask_win.size)  # already excludes center? no, center included in size but set False so ok

            if total <= 0:
                continue

            p_valid = n_valid / float(total)

            if (n_valid >= th.min_valid_pixels) and (p_valid >= th.min_valid_ratio):
                swir_win = swir_bt[i0:i1, j0:j1][valid_win]
                btd_win = btd[i0:i1, j0:j1][valid_win]
                swir_base_win = swir_base[i0:i1, j0:j1][valid_win]
                btd_base_win = btd_base[i0:i1, j0:j1][valid_win]

                swir_med = float(np.median(swir_win))
                btd_med = float(np.median(btd_win))

                swir_rmsd = float(np.sqrt(np.mean((swir_win - swir_base_win) ** 2)) + EPS)
                btd_rmsd = float(np.sqrt(np.mean((btd_win - btd_base_win) ** 2)) + EPS)

                return {
                    "swir": (swir_med, swir_rmsd),
                    "btd": (btd_med, btd_rmsd),
                    "window_size": win,
                    "n_valid": n_valid,
                }

            if not expand:
                break

        return None

    def _cloud_rejection_test(
        self,
        swir_bt: np.ndarray,
        btd: np.ndarray,
        swir_base: np.ndarray,
        btd_base: np.ndarray,
        fire_mask: np.ndarray,
        pot_fire: np.ndarray,
        is_day: np.ndarray,
        cloud_mask: np.ndarray,
        land_mask: np.ndarray,
    ) -> np.ndarray:
        """Pc>0.1이면 15x15-7x7 테두리로 통계 재계산 후 Context 재검사"""
        th = self.THRESHOLDS
        rejected = np.zeros_like(fire_mask, dtype=bool)

        H, W = fire_mask.shape

        # 유효 마스크 (land & ~cloud & finite)
        valid = land_mask & (~cloud_mask) & np.isfinite(swir_bt) & np.isfinite(btd)

        # neighborhood stats exclude: pot_fire + fire_mask (자기 자신 포함 오염 방지)
        exclude = pot_fire | fire_mask

        ys, xs = np.where(fire_mask)
        for i, j in zip(ys.tolist(), xs.tolist()):
            # 7x7에서 Pc 계산
            i0, i1, j0, j1 = _window_bounds(i, j, 3, H, W)
            cloud_win = cloud_mask[i0:i1, j0:j1]
            pc = float(np.count_nonzero(cloud_win)) / float(cloud_win.size)

            if pc <= th.cloud_rejection_ratio:
                continue

            # 15x15 테두리(7x7 제외)
            i0o, i1o, j0o, j1o = _window_bounds(i, j, 7, H, W)
            win_h, win_w = (i1o - i0o), (j1o - j0o)
            ci, cj = i - i0o, j - j0o

            ring = _outer_ring_mask(win_h, win_w, inner_half=3, outer_half=7, ci=ci, cj=cj)

            valid_ring = ring & valid[i0o:i1o, j0o:j1o] & (~exclude[i0o:i1o, j0o:j1o])

            if np.count_nonzero(valid_ring) < th.min_valid_pixels:
                rejected[i, j] = True
                continue

            swir_win = swir_bt[i0o:i1o, j0o:j1o][valid_ring]
            btd_win = btd[i0o:i1o, j0o:j1o][valid_ring]
            swir_base_win = swir_base[i0o:i1o, j0o:j1o][valid_ring]
            btd_base_win = btd_base[i0o:i1o, j0o:j1o][valid_ring]

            swir_med = float(np.median(swir_win))
            btd_med = float(np.median(btd_win))
            swir_rmsd = float(np.sqrt(np.mean((swir_win - swir_base_win) ** 2)) + EPS)
            btd_rmsd = float(np.sqrt(np.mean((btd_win - btd_base_win) ** 2)) + EPS)

            if bool(is_day[i, j]):
                alpha, beta, gamma, tau = th.day_alpha, th.day_beta, th.day_gamma, th.day_tau
            else:
                alpha, beta, gamma, tau = th.night_alpha, th.night_beta, th.night_gamma, th.night_tau

            v1 = (swir_bt[i, j] - swir_med) / (swir_rmsd + EPS)
            v2 = (btd[i, j] - btd_med) / (btd_rmsd + EPS)
            v3 = (swir_bt[i, j] - swir_med)
            v4 = (btd[i, j] - btd_med)

            if not ((v1 > alpha) and (v2 > beta) and (v3 > gamma) and (v4 > tau)):
                rejected[i, j] = True

        return rejected

    def _urban_rejection_test(
        self,
        swir_bt: np.ndarray,
        btd: np.ndarray,
        swir_base: np.ndarray,
        btd_base: np.ndarray,
        vis_ref: np.ndarray,
        nir_ref: np.ndarray,
        swir_ref: Optional[np.ndarray],
        fire_mask: np.ndarray,
        pot_fire: np.ndarray,
        is_day: np.ndarray,
        cloud_mask: np.ndarray,
        land_mask: np.ndarray,
    ) -> np.ndarray:
        """Pf≥0.1 조건 + NDVI/NBR 1차/2차 테스트(주간만)"""
        th = self.THRESHOLDS
        rejected = np.zeros_like(fire_mask, dtype=bool)
        H, W = fire_mask.shape

        valid = land_mask & (~cloud_mask) & np.isfinite(swir_bt) & np.isfinite(btd)

        with np.errstate(divide="ignore", invalid="ignore"):
            ndvi = (nir_ref - vis_ref) / (nir_ref + vis_ref + EPS)
            ndvi = ndvi.astype(np.float32)
        if swir_ref is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                nbr = (nir_ref - swir_ref) / (nir_ref + swir_ref + EPS)
                nbr = nbr.astype(np.float32)
        else:
            nbr = np.full_like(ndvi, 0.0, dtype=np.float32)

        ndvi_base = self._create_base_plane(ndvi, ~valid)
        nbr_base = self._create_base_plane(nbr, ~valid)

        exclude = pot_fire | fire_mask  # neighborhood stats에서 제외

        ys, xs = np.where(fire_mask & is_day)
        for i, j in zip(ys.tolist(), xs.tolist()):
            # Pf 계산: 7x7(기본) 내 산불 비율 (유효픽셀 기준)
            i0, i1, j0, j1 = _window_bounds(i, j, 3, H, W)
            valid_win = valid[i0:i1, j0:j1]
            denom = int(np.count_nonzero(valid_win))
            if denom <= 0:
                rejected[i, j] = True
                continue
            pf = float(np.count_nonzero(fire_mask[i0:i1, j0:j1] & valid_win)) / float(denom)

            if pf < th.urban_rejection_ratio:
                continue

            # 1차 테스트(강한 신호면 유지)
            stats = self._get_context_statistics(
                swir_bt, btd, swir_base, btd_base,
                i, j,
                valid_mask=valid,
                exclude_mask=exclude,
                window_size=th.initial_window,
                expand=False,
            )
            keep = False
            if stats is not None:
                swir_med, swir_rmsd = stats["swir"]
                btd_med, btd_rmsd = stats["btd"]
                v1 = (swir_bt[i, j] - swir_med) / (swir_rmsd + EPS)
                v2 = (btd[i, j] - btd_med) / (btd_rmsd + EPS)
                if (v1 > th.urban_first_alpha) and (v2 > th.urban_first_beta):
                    keep = True

            if keep:
                continue

            # 2차 테스트(NDVI/NBR)
            nd_stats = self._get_index_statistics(
                ndvi, nbr, ndvi_base, nbr_base,
                i, j,
                valid_mask=valid,
                exclude_mask=exclude,
                window_size=th.initial_window,
            )
            if nd_stats is None:
                rejected[i, j] = True
                continue

            ndvi_med, ndvi_rmsd = nd_stats["ndvi"]
            nbr_med, nbr_rmsd = nd_stats["nbr"]

            ndvi_norm = (ndvi[i, j] - ndvi_med) / (ndvi_rmsd + EPS)
            nbr_norm = (nbr[i, j] - nbr_med) / (nbr_rmsd + EPS)

            # 조건: 둘 다 omega보다 커야 유지. 아니면 제거.
            if (ndvi_norm <= th.urban_second_ndvi) or (nbr_norm <= th.urban_second_nbr):
                rejected[i, j] = True

        return rejected

    def _get_index_statistics(
        self,
        ndvi: np.ndarray,
        nbr: np.ndarray,
        ndvi_base: np.ndarray,
        nbr_base: np.ndarray,
        i: int,
        j: int,
        valid_mask: np.ndarray,
        exclude_mask: np.ndarray,
        window_size: int = 7,
    ) -> Optional[Dict]:
        th = self.THRESHOLDS
        H, W = ndvi.shape

        half = window_size // 2
        i0, i1, j0, j1 = _window_bounds(i, j, half, H, W)

        mask_win = np.ones((i1 - i0, j1 - j0), dtype=bool)
        ci, cj = i - i0, j - j0
        mask_win[ci, cj] = False

        valid_win = valid_mask[i0:i1, j0:j1] & mask_win & (~exclude_mask[i0:i1, j0:j1])
        if np.count_nonzero(valid_win) < th.min_valid_pixels:
            return None

        ndvi_win = ndvi[i0:i1, j0:j1][valid_win]
        nbr_win = nbr[i0:i1, j0:j1][valid_win]
        ndvi_base_win = ndvi_base[i0:i1, j0:j1][valid_win]
        nbr_base_win = nbr_base[i0:i1, j0:j1][valid_win]

        ndvi_med = float(np.median(ndvi_win))
        nbr_med = float(np.median(nbr_win))
        ndvi_rmsd = float(np.sqrt(np.mean((ndvi_win - ndvi_base_win) ** 2)) + EPS)
        nbr_rmsd = float(np.sqrt(np.mean((nbr_win - nbr_base_win) ** 2)) + EPS)

        return {"ndvi": (ndvi_med, ndvi_rmsd), "nbr": (nbr_med, nbr_rmsd)}

    def _stability_filter(self, cur_fire: np.ndarray, prev_fire: np.ndarray) -> np.ndarray:
        """현재 산불(raw) 화소를 3x3 내 이전 산불 존재 시에만 유지"""
        th = self.THRESHOLDS
        H, W = cur_fire.shape
        out = np.zeros_like(cur_fire, dtype=bool)

        ys, xs = np.where(cur_fire)
        for i, j in zip(ys.tolist(), xs.tolist()):
            i0, i1, j0, j1 = _window_bounds(i, j, th.stability_half, H, W)
            if np.any(prev_fire[i0:i1, j0:j1]):
                out[i, j] = True
        return out


if __name__ == "__main__":
    # 모듈 단독 실행 시: 간단 self-check
    print("ImprovedFireDetector module loaded. Import and use detect_fire().")
