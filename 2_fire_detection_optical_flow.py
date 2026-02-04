#!/usr/bin/env python3
"""
천리안위성 2A호 산불탐지 알고리즘 구현 및 Optical Flow 시각화
Based on GK2A FF Algorithm ATBD v1.1
"""

import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import cv2
from scipy.ndimage import median_filter
from typing import Tuple, Dict, Optional, List
import warnings
warnings.filterwarnings('ignore')

import re
from datetime import datetime, timedelta
from functools import lru_cache

# GK2A L1B reader (DN → physical using conversion_table)
from gk2a_reader import batch_read_channels


class FireDetector:
    """천리안위성 2A호 산불탐지 알고리즘"""
    
    # 알고리즘 임계값 (ATBD Table 2.6 기반)
    THRESHOLDS = {
        'sza_day_night': 85.0,  # 주야간 구분 태양천정각
        'abs_fire_night': 320.0,  # 야간 절대산불 온도 (K)
        'abs_fire_day': 350.0,    # 주간 절대산불 온도 (K)
        'pot_fire_swir_diff': 2.0,  # 산불후보 SWIR 온도차 (K)
        'pot_fire_btd_diff': 2.0,   # 산불후보 BTD 온도차 (K)
        'pot_fire_nir_ref': 0.35,   # 주간 NIR 반사율 임계값
        
        # 야간 Context Test
        'night_alpha': 2.0,
        'night_beta': 4.0,
        'night_gamma': 2.0,
        'night_tau': 2.0,
        
        # 주간 Context Test  
        'day_alpha': 2.5,
        'day_beta': 6.3,
        'day_gamma': 4.0,
        'day_tau': 2.5,
        
        'min_valid_pixels': 8,  # 최소 유효 화소 수
        'min_valid_ratio': 0.25,  # 최소 유효 화소 비율
    }
    
    def __init__(self, median_filter_size: int = 7):
        """
        Args:
            median_filter_size: 온도 기본도 생성용 중앙값 필터 크기
        """
        self.median_filter_size = median_filter_size
        
    def detect_fire(self, 
                   swir_bt: np.ndarray,  # Ch07 brightness temperature
                   tir_bt: np.ndarray,   # Ch14 brightness temperature
                   vis_ref: Optional[np.ndarray] = None,  # Ch03 reflectance
                   nir_ref: Optional[np.ndarray] = None,  # Ch04 reflectance
                   sza: Optional[np.ndarray] = None,  # Solar zenith angle
                   cloud_mask: Optional[np.ndarray] = None,
                   land_mask: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        산불탐지 메인 알고리즘
        
        Returns:
            dict: {
                'fire_mask': 최종 산불 마스크 (0: 비산불, 1: 산불)
                'abs_fire': 절대산불 마스크
                'pot_fire': 산불후보 마스크
                'btd': 채널온도차이
                'swir_base': SWIR 기본도
                'btd_base': BTD 기본도
            }
        """
        # 입력 검증
        assert swir_bt.shape == tir_bt.shape, "SWIR과 TIR 크기가 다릅니다"
        
        # 마스크 초기화
        if cloud_mask is None:
            cloud_mask = np.zeros_like(swir_bt, dtype=bool)
        if land_mask is None:
            land_mask = np.ones_like(swir_bt, dtype=bool)
            
        # 주야간 구분
        is_day = self._determine_daytime(sza)
        
        # BTD (Brightness Temperature Difference) 계산
        btd = swir_bt - tir_bt
        
        # 온도 기본도 생성 (median filter)
        swir_base = self._create_base_plane(swir_bt, cloud_mask)
        btd_base = self._create_base_plane(btd, cloud_mask)
        
        # Step 1: 절대산불 탐지
        abs_fire = self._absolute_fire_test(swir_bt, is_day)
        
        # Step 2: 산불후보화소 선정
        pot_fire = self._potential_fire_test(
            swir_bt, btd, swir_base, btd_base,
            nir_ref, is_day, cloud_mask, land_mask
        )
        
        # Step 3: 주변영역 대비 상대온도 비교 (Context Test)
        context_fire = self._context_test(
            swir_bt, btd, swir_base, btd_base,
            pot_fire, is_day, cloud_mask, land_mask
        )
        
        # 최종 산불 마스크 (절대산불 + Context 통과)
        fire_mask = abs_fire | context_fire
        
        # 구름 및 육지 마스킹 적용
        fire_mask = fire_mask & land_mask & ~cloud_mask
        
        return {
            'fire_mask': fire_mask.astype(np.uint8),
            'abs_fire': abs_fire.astype(np.uint8),
            'pot_fire': pot_fire.astype(np.uint8),
            'btd': btd,
            'swir_base': swir_base,
            'btd_base': btd_base,
            'is_day': is_day
        }
    
    def _determine_daytime(self, sza: Optional[np.ndarray]) -> bool:
        """주야간 구분"""
        if sza is None:
            return True  # SZA 없으면 주간으로 가정
        return np.median(sza) < self.THRESHOLDS['sza_day_night']
    
    def _create_base_plane(self, data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """온도 기본도 생성 (중앙값 필터)"""
        # 마스킹된 영역은 NaN으로 처리
        data_masked = data.copy()
        data_masked[mask] = np.nan
        
        # 중앙값 필터 적용
        base = median_filter(data_masked, size=self.median_filter_size)
        
        return base
    
    def _absolute_fire_test(self, swir_bt: np.ndarray, is_day: bool) -> np.ndarray:
        """절대산불 테스트 (Equation 5, 6)"""
        threshold = (self.THRESHOLDS['abs_fire_day'] if is_day 
                    else self.THRESHOLDS['abs_fire_night'])
        return swir_bt > threshold
    
    def _potential_fire_test(self,
                            swir_bt: np.ndarray,
                            btd: np.ndarray,
                            swir_base: np.ndarray,
                            btd_base: np.ndarray,
                            nir_ref: Optional[np.ndarray],
                            is_day: bool,
                            cloud_mask: np.ndarray,
                            land_mask: np.ndarray) -> np.ndarray:
        """산불후보화소 선정 (Equation 7, 8)"""
        # 기본 조건: SWIR과 BTD가 기본도보다 높음
        cond1 = (swir_bt - swir_base) > self.THRESHOLDS['pot_fire_swir_diff']
        cond2 = (btd - btd_base) > self.THRESHOLDS['pot_fire_btd_diff']
        
        pot_fire = cond1 & cond2 & land_mask & ~cloud_mask
        
        # 주간의 경우 NIR 반사율 추가 조건
        if is_day and nir_ref is not None:
            cond3 = nir_ref < self.THRESHOLDS['pot_fire_nir_ref']
            pot_fire = pot_fire & cond3
            
        return pot_fire
    
    def _context_test(self,
                     swir_bt: np.ndarray,
                     btd: np.ndarray,
                     swir_base: np.ndarray,
                     btd_base: np.ndarray,
                     pot_fire: np.ndarray,
                     is_day: bool,
                     cloud_mask: np.ndarray,
                     land_mask: np.ndarray) -> np.ndarray:
        """주변영역 대비 상대온도 비교 (Context Test, Equation 9-12)"""
        result = np.zeros_like(pot_fire, dtype=bool)
        
        # 임계값 선택
        th = self.THRESHOLDS
        if is_day:
            alpha, beta, gamma, tau = th['day_alpha'], th['day_beta'], th['day_gamma'], th['day_tau']
        else:
            alpha, beta, gamma, tau = th['night_alpha'], th['night_beta'], th['night_gamma'], th['night_tau']
        
        # 산불후보화소 각각에 대해 주변영역 분석
        pot_indices = np.argwhere(pot_fire)
        
        for idx in pot_indices:
            i, j = idx
            
            # 주변영역 추출 (7x7부터 시작, 최대 15x15)
            context_stats = self._get_context_statistics(
                swir_bt, btd, swir_base, btd_base,
                i, j, cloud_mask, land_mask
            )
            
            if context_stats is None:
                continue
                
            swir_median, swir_rmsd = context_stats['swir']
            btd_median, btd_rmsd = context_stats['btd']
            
            # Context Test (Equation 9-12)
            if swir_rmsd > 0 and btd_rmsd > 0:
                cond1 = (swir_bt[i, j] - swir_median) / swir_rmsd > alpha
                cond2 = (btd[i, j] - btd_median) / btd_rmsd > beta
            else:
                cond1 = cond2 = False
                
            cond3 = (swir_bt[i, j] - swir_median) > gamma
            cond4 = (btd[i, j] - btd_median) > tau
            
            if cond1 and cond2 and cond3 and cond4:
                result[i, j] = True
                
        return result
    
    def _get_context_statistics(self,
                               swir_bt: np.ndarray,
                               btd: np.ndarray,
                               swir_base: np.ndarray,
                               btd_base: np.ndarray,
                               i: int, j: int,
                               cloud_mask: np.ndarray,
                               land_mask: np.ndarray) -> Optional[Dict]:
        """주변영역 통계량 계산 (7x7 → 15x15 확장)"""
        h, w = swir_bt.shape
        
        # 주변영역 크기를 7부터 15까지 확장
        for win_size in range(7, 16, 2):
            half = win_size // 2
            
            # 경계 체크
            i_min = max(0, i - half)
            i_max = min(h, i + half + 1)
            j_min = max(0, j - half)
            j_max = min(w, j + half + 1)
            
            # 주변영역 추출 (중심 화소 제외)
            window_mask = np.ones((i_max - i_min, j_max - j_min), dtype=bool)
            center_i = i - i_min
            center_j = j - j_min
            if 0 <= center_i < window_mask.shape[0] and 0 <= center_j < window_mask.shape[1]:
                window_mask[center_i, center_j] = False
            
            # 유효한 화소 선택 (육지 & 구름 아님)
            valid_mask = (land_mask[i_min:i_max, j_min:j_max] & 
                         ~cloud_mask[i_min:i_max, j_min:j_max] &
                         window_mask)
            
            n_valid = np.sum(valid_mask)
            n_total = valid_mask.size
            
            # 유효성 체크
            if (n_valid >= self.THRESHOLDS['min_valid_pixels'] and 
                n_valid / n_total >= self.THRESHOLDS['min_valid_ratio']):
                
                # 통계량 계산
                swir_context = swir_bt[i_min:i_max, j_min:j_max][valid_mask]
                btd_context = btd[i_min:i_max, j_min:j_max][valid_mask]
                
                swir_base_context = swir_base[i_min:i_max, j_min:j_max][valid_mask]
                btd_base_context = btd_base[i_min:i_max, j_min:j_max][valid_mask]
                
                return {
                    'swir': (np.median(swir_context), 
                            self._rmsd(swir_context, swir_base_context)),
                    'btd': (np.median(btd_context),
                           self._rmsd(btd_context, btd_base_context))
                }
        
        return None
    
    @staticmethod
    def _rmsd(data: np.ndarray, base: np.ndarray) -> float:
        """평균제곱근편차 계산"""
        return np.sqrt(np.mean((data - base) ** 2))


class OpticalFlowCalculator:
    """다양한 Optical Flow 알고리즘"""
    
    METHODS = {
        'lucas-kanade': 'Lucas-Kanade (sparse)',
        'farneback': 'Farneback (dense)',
        'tvl1': 'TV-L1 (dense)',
        'dis': 'DIS (dense)',
        'deepflow': 'DeepFlow (dense)'
    }
    
    def __init__(self, method: str = 'farneback'):
        """
        Args:
            method: optical flow 방법 ('lucas-kanade', 'farneback', 'tvl1', 'dis', 'deepflow')
        """
        self.method = method.lower()
        if self.method not in self.METHODS:
            raise ValueError(f"지원하지 않는 방법입니다. 사용 가능: {list(self.METHODS.keys())}")
    
    def calculate_flow(self, 
                      prev_frame: np.ndarray,
                      curr_frame: np.ndarray,
                      fire_mask: Optional[np.ndarray] = None) -> Dict:
        """
        Optical Flow 계산
        
        Args:
            prev_frame: 이전 프레임 (2D array)
            curr_frame: 현재 프레임 (2D array)
            fire_mask: 화재 픽셀 마스크 (sparse 방법용)
            
        Returns:
            dict: {
                'flow': flow 벡터 (H, W, 2) 또는 points
                'magnitude': flow 크기
                'angle': flow 방향
            }
        """
        # 정규화 (0-255)
        prev_norm = self._normalize_frame(prev_frame)
        curr_norm = self._normalize_frame(curr_frame)
        
        if self.method == 'lucas-kanade':
            return self._lucas_kanade(prev_norm, curr_norm, fire_mask)
        elif self.method == 'farneback':
            return self._farneback(prev_norm, curr_norm)
        elif self.method == 'tvl1':
            return self._tvl1(prev_norm, curr_norm)
        elif self.method == 'dis':
            return self._dis(prev_norm, curr_norm)
        elif self.method == 'deepflow':
            return self._deepflow(prev_norm, curr_norm)
    
    def _normalize_frame(self, frame: np.ndarray) -> np.ndarray:
        """프레임을 0-255 범위로 정규화"""
        frame_valid = frame[~np.isnan(frame)]
        if len(frame_valid) == 0:
            return np.zeros_like(frame, dtype=np.uint8)
        
        vmin, vmax = np.percentile(frame_valid, [2, 98])
        if vmax - vmin < 1e-6:
            return np.zeros_like(frame, dtype=np.uint8)
            
        normalized = np.clip((frame - vmin) / (vmax - vmin) * 255, 0, 255)
        return normalized.astype(np.uint8)
    
    def _lucas_kanade(self, prev: np.ndarray, curr: np.ndarray, 
                     fire_mask: Optional[np.ndarray]) -> Dict:
        """Lucas-Kanade Optical Flow (sparse)"""
        # 화재 픽셀을 feature points로 사용
        if fire_mask is not None and np.any(fire_mask):
            points = np.argwhere(fire_mask).astype(np.float32)
            points = points[:, [1, 0]]  # (x, y) 순서로 변경
        else:
            # 화재 마스크가 없으면 Good Features to Track 사용
            points = cv2.goodFeaturesToTrack(
                prev, maxCorners=200, qualityLevel=0.01,
                minDistance=10, blockSize=7
            )
            if points is None:
                return {'flow': None, 'magnitude': None, 'angle': None, 'points': None}
            points = points.reshape(-1, 2)
        
        # LK parameters
        lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Calculate optical flow
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            prev, curr, points, None, **lk_params
        )
        
        # 성공한 점들만 선택
        if status is not None:
            good_old = points[status.ravel() == 1]
            good_new = new_points[status.ravel() == 1]
            
            flow_vectors = good_new - good_old
            magnitude = np.linalg.norm(flow_vectors, axis=1)
            angle = np.arctan2(flow_vectors[:, 1], flow_vectors[:, 0])
            
            return {
                'flow': flow_vectors,
                'magnitude': magnitude,
                'angle': angle,
                'points_old': good_old,
                'points_new': good_new,
                'method': 'sparse'
            }
        
        return {'flow': None, 'magnitude': None, 'angle': None, 'points': None}
    
    def _farneback(self, prev: np.ndarray, curr: np.ndarray) -> Dict:
        """Farneback Optical Flow (dense)"""
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2,
            flags=0
        )
        
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        return {
            'flow': flow,
            'magnitude': magnitude,
            'angle': angle,
            'method': 'dense'
        }
    
    def _tvl1(self, prev: np.ndarray, curr: np.ndarray) -> Dict:
        """TV-L1 Optical Flow (dense)"""
        optical_flow = cv2.optflow.DualTVL1OpticalFlow_create()
        flow = optical_flow.calc(prev, curr, None)
        
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        return {
            'flow': flow,
            'magnitude': magnitude,
            'angle': angle,
            'method': 'dense'
        }
    
    def _dis(self, prev: np.ndarray, curr: np.ndarray) -> Dict:
        """DIS Optical Flow (dense)"""
        optical_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = optical_flow.calc(prev, curr, None)
        
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        return {
            'flow': flow,
            'magnitude': magnitude,
            'angle': angle,
            'method': 'dense'
        }
    
    def _deepflow(self, prev: np.ndarray, curr: np.ndarray) -> Dict:
        """DeepFlow Optical Flow (dense) - OpenCV contrib 필요"""
        optical_flow = cv2.optflow.createOptFlow_DeepFlow()
        flow = optical_flow.calc(prev, curr, None)
        
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        
        return {
            'flow': flow,
            'magnitude': magnitude,
            'angle': angle,
            'method': 'dense'
        }


class FireFlowVisualizer:
    """산불탐지 및 Optical Flow 시각화 (실제 GK2A L1B 지원)"""

    def __init__(self,
                 flow_method: str = 'farneback',
                 conversion_table_dir: Path = Path('./conversion_table'),
                 cache_size: int = 4):
        """
        Args:
            flow_method: optical flow 계산 방법
            conversion_table_dir: conversion_table 디렉토리 (DN→물리값 변환에 사용)
            cache_size: 최근 프레임 캐시 개수 (IO 감소용)
        """
        self.detector = FireDetector()
        self.flow_calculator = OpticalFlowCalculator(method=flow_method)
        self.conversion_table_dir = conversion_table_dir
        self._cache_size = max(1, int(cache_size))
        self._frame_cache: Dict[str, Dict] = {}  # key=timestamp_str

    # -----------------------------
    # Pair building utilities
    # -----------------------------
    _TS_RE = re.compile(r'(\d{12})(?=\.nc$)', re.IGNORECASE)

    @classmethod
    def _parse_timestamp(cls, p: Path) -> Optional[datetime]:
        m = cls._TS_RE.search(p.name)
        if not m:
            return None
        try:
            return datetime.strptime(m.group(1), "%Y%m%d%H%M")
        except Exception:
            return None

    @staticmethod
    def build_pairs(input_dir: Path,
                    swir_key: str = "sw038",
                    tir_key: str = "ir112") -> List[Tuple[datetime, Path, Path]]:
        """
        input_dir에서 SWIR/TIR 파일을 찾아 timestamp 기준으로 매칭한 pair 리스트 반환
        """
        input_dir = Path(input_dir)
        swir_files = list(input_dir.glob(f"*{swir_key}*.nc"))
        tir_files  = list(input_dir.glob(f"*{tir_key}*.nc"))

        def parse_ts(p: Path) -> Optional[datetime]:
            m = re.search(r'(\d{12})(?=\.nc$)', p.name, re.IGNORECASE)
            if not m:
                return None
            try:
                return datetime.strptime(m.group(1), "%Y%m%d%H%M")
            except Exception:
                return None

        swir_by_ts = {}
        for p in swir_files:
            ts = parse_ts(p)
            if ts is not None:
                swir_by_ts[ts] = p

        tir_by_ts = {}
        for p in tir_files:
            ts = parse_ts(p)
            if ts is not None:
                tir_by_ts[ts] = p

        common = sorted(set(swir_by_ts.keys()) & set(tir_by_ts.keys()))
        pairs = [(ts, swir_by_ts[ts], tir_by_ts[ts]) for ts in common]
        return pairs

    # -----------------------------
    # Main processing
    # -----------------------------
    def process_and_visualize(self,
                              pairs: List[Tuple[datetime, Path, Path]],
                              time_delta_minutes: int = 2,
                              output_dir: Path = Path('./output'),
                              max_frames: Optional[int] = None):
        """
        (timestamp, SW038_file, IR112_file) pair 리스트를 받아 산불탐지 + Optical Flow 시각화

        Args:
            pairs: 시간순 정렬된 (datetime, swir_path, tir_path)
            time_delta_minutes: Optical Flow 계산용 시간 간격 (분)
            output_dir: 출력 디렉토리
            max_frames: 처리 프레임 제한 (디버그용)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        if not pairs:
            print("오류: SW038/IR112 매칭 pair가 없습니다. 파일명이 채널/시간을 포함하는지 확인하세요.")
            return

        # 시간 → 인덱스 매핑 (정확히 time_delta만큼 이전 프레임 찾기 위해)
        idx_by_time = {ts: i for i, (ts, _, _) in enumerate(pairs)}

        if max_frames is not None:
            pairs = pairs[:max_frames]

        print(f"매칭된 pair: {len(pairs)}개")
        print(f"첫 프레임: {pairs[0][0].strftime('%Y-%m-%d %H:%M')} | 마지막 프레임: {pairs[-1][0].strftime('%Y-%m-%d %H:%M')}")
        print(f"Optical Flow 시간 간격: {time_delta_minutes}분 (timestamp 기준 매칭)")

        for i, (ts, swir_file, tir_file) in enumerate(pairs):
            print(f"\n처리 중: {ts.strftime('%Y%m%d%H%M')} | {swir_file.name} + {tir_file.name}")

            # 현재 프레임 읽기
            curr_data = self._read_pair(ts, swir_file, tir_file)
            if curr_data is None:
                continue

            # 산불 탐지
            fire_result = self.detector.detect_fire(
                swir_bt=curr_data['swir_bt'],
                tir_bt=curr_data['tir_bt'],
                vis_ref=curr_data.get('vis_ref'),
                nir_ref=curr_data.get('nir_ref')
            )

            # Optical Flow 계산 (정확히 time_delta_minutes 이전 timestamp가 있을 때만)
            flow_result = None
            prev_ts = ts - timedelta(minutes=time_delta_minutes)
            prev_idx = idx_by_time.get(prev_ts)

            if prev_idx is not None and prev_idx < i:
                prev_swir = pairs[prev_idx][1]
                prev_tir  = pairs[prev_idx][2]
                prev_data = self._read_pair(prev_ts, prev_swir, prev_tir)
                if prev_data is not None:
                    flow_result = self.flow_calculator.calculate_flow(
                        prev_frame=prev_data['swir_bt'],
                        curr_frame=curr_data['swir_bt'],
                        fire_mask=fire_result['fire_mask']
                    )
            else:
                # 이전 프레임이 없거나 누락된 경우는 flow 생략
                pass

            # 시각화 저장
            output_path = output_dir / f"fire_flow_{swir_file.stem}.png"
            self._create_visualization(
                curr_data, fire_result, flow_result,
                output_path, time_delta_minutes
            )
            print(f"저장 완료: {output_path}")

    def _read_pair(self, ts: datetime, swir_file: Path, tir_file: Path) -> Optional[Dict]:
        """
        SW038 + IR112를 읽어서 (Kelvin)로 반환.
        내부적으로 conversion_table을 사용하며, 간단한 LRU 캐시를 둡니다.
        """
        key = ts.strftime("%Y%m%d%H%M")

        # 캐시 히트
        if key in self._frame_cache:
            return self._frame_cache[key]

        try:
            data = batch_read_channels(
                {'SW038': swir_file, 'IR112': tir_file},
                conversion_table_dir=self.conversion_table_dir
            )

            swir_bt = data.get('sw038', None)
            tir_bt  = data.get('ir112', None)

            if swir_bt is None or tir_bt is None:
                print(f"  ⚠️ 읽기 실패: sw038/ir112 중 누락 (swir={swir_bt is not None}, tir={tir_bt is not None})")
                return None

            # shape mismatch 방지 (이상치/부분영역 등)
            if swir_bt.shape != tir_bt.shape:
                h = min(swir_bt.shape[0], tir_bt.shape[0])
                w = min(swir_bt.shape[1], tir_bt.shape[1])
                swir_bt = swir_bt[:h, :w]
                tir_bt  = tir_bt[:h, :w]
                print(f"  ⚠️ shape mismatch → crop to ({h}, {w})")

            out = {
                'swir_bt': swir_bt.astype(np.float32),
                'tir_bt': tir_bt.astype(np.float32),
                'filename': f"{swir_file.name} | {tir_file.name}",
                'time': ts,
                # day-time용 VI006 등을 붙일 경우 여기에 넣으면 됩니다:
                # 'nir_ref': data.get('vi006')
            }

            # 캐시 관리 (간단한 FIFO eviction)
            self._frame_cache[key] = out
            if len(self._frame_cache) > self._cache_size:
                # 가장 오래된 1개 제거
                oldest_key = sorted(self._frame_cache.keys())[0]
                if oldest_key != key:
                    self._frame_cache.pop(oldest_key, None)

            return out

        except Exception as e:
            print(f"오류: pair 읽기 실패 - {e}")
            import traceback
            traceback.print_exc()
            return None

    def _create_visualization(self,
                                data: Dict,
                                fire_result: Dict,
                                flow_result: Optional[Dict],
                                output_path: Path,
                                time_delta: int):
            """4분할 시각화 생성"""
            fig = plt.figure(figsize=(16, 12))
            gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
            # 1. SW038 (SWIR) 채널
            ax1 = fig.add_subplot(gs[0, 0])
            im1 = ax1.imshow(data['swir_bt'], cmap='hot', vmin=250, vmax=350)
            ax1.set_title('Ch07 - SW038 (3.83μm)\nBrightness Temperature', fontsize=12)
            plt.colorbar(im1, ax=ax1, label='Temperature (K)')
        
            # 2. IR112 (TIR) 채널
            ax2 = fig.add_subplot(gs[0, 1])
            im2 = ax2.imshow(data['tir_bt'], cmap='coolwarm', vmin=250, vmax=320)
            ax2.set_title('Ch14 - IR112 (11.2μm)\nBrightness Temperature', fontsize=12)
            plt.colorbar(im2, ax=ax2, label='Temperature (K)')
        
            # 3. BTD (Brightness Temperature Difference)
            ax3 = fig.add_subplot(gs[1, 0])
            btd = fire_result['btd']
            im3 = ax3.imshow(btd, cmap='RdYlBu_r', vmin=-10, vmax=30)
            ax3.set_title('BTD (SW038 - IR112)', fontsize=12)
            plt.colorbar(im3, ax=ax3, label='Temperature Difference (K)')
        
            # 화재 픽셀 표시
            fire_y, fire_x = np.where(fire_result['fire_mask'])
            ax3.scatter(fire_x, fire_y, c='red', s=10, marker='x', label='Fire pixels')
            ax3.legend(loc='upper right')
        
            # 4. Optical Flow
            ax4 = fig.add_subplot(gs[1, 1])
            if flow_result is not None and flow_result['flow'] is not None:
                if flow_result['method'] == 'sparse':
                    # Sparse flow: 화살표로 표시
                    ax4.imshow(data['swir_bt'], cmap='gray', alpha=0.5)
                
                    points_old = flow_result['points_old']
                    points_new = flow_result['points_new']
                
                    for (x0, y0), (x1, y1) in zip(points_old, points_new):
                        ax4.arrow(x0, y0, x1-x0, y1-y0,
                                head_width=3, head_length=3,
                                fc='red', ec='red', alpha=0.7)
                
                    ax4.set_title(f'Optical Flow (Lucas-Kanade)\n{time_delta}min before',
                                fontsize=12)
                else:
                    # Dense flow: HSV 색상으로 표시
                    flow = flow_result['flow']
                    magnitude = flow_result['magnitude']
                    angle = flow_result['angle']
                
                    # HSV 시각화
                    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
                    hsv[..., 0] = angle * 180 / np.pi / 2  # Hue: 방향
                    hsv[..., 1] = 255  # Saturation: 최대
                    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)  # Value: 크기
                
                    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                
                    ax4.imshow(rgb)
                    ax4.set_title(f'Optical Flow ({self.flow_calculator.method.upper()})\n'
                                f'{time_delta}min before', fontsize=12)
                
                    # Flow 화살표 샘플 표시 (화재 픽셀만)
                    if fire_result['fire_mask'].any():
                        step = 20
                        fire_mask_sub = fire_result['fire_mask'][::step, ::step]
                        y_sub, x_sub = np.where(fire_mask_sub)
                    
                        for y, x in zip(y_sub * step, x_sub * step):
                            if y < flow.shape[0] and x < flow.shape[1]:
                                dx, dy = flow[y, x]
                                ax4.arrow(x, y, dx*5, dy*5,
                                        head_width=3, head_length=3,
                                        fc='white', ec='white', alpha=0.8, linewidth=1.5)
            else:
                ax4.imshow(data['swir_bt'], cmap='gray')
                ax4.set_title('Optical Flow\n(no previous frame)', fontsize=12)
        
            # 전체 제목
            fig.suptitle(f'GK2A Fire Detection & Optical Flow\n{data["filename"]}',
                        fontsize=14, fontweight='bold')
        
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

def main():
    """메인 실행 함수 (실제 GK2A L1B: SW038 + IR112 pair 기반)"""
    import argparse

    parser = argparse.ArgumentParser(
        description='천리안위성 2A호 산불탐지 및 Optical Flow 시각화 (SW038+IR112)'
    )
    parser.add_argument('input_dir', type=Path,
                        help='NetCDF 파일이 있는 디렉토리')
    parser.add_argument('--output-dir', type=Path, default=Path('./output'),
                        help='출력 디렉토리 (기본값: ./output)')
    parser.add_argument('--conversion-table-dir', type=Path, default=Path('./conversion_table'),
                        help='conversion_table 디렉토리 (기본값: ./conversion_table)')
    parser.add_argument('--flow-method', type=str, default='farneback',
                        choices=['lucas-kanade', 'farneback', 'tvl1', 'dis', 'deepflow'],
                        help='Optical Flow 계산 방법')
    parser.add_argument('--time-delta', type=int, default=2,
                        help='Optical Flow 계산용 시간 간격 (분, 기본값: 2)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='처리할 최대 프레임 수 (디버그용)')

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"오류: 입력 디렉토리가 없습니다: {input_dir}")
        return

    # SW038/IR112 pair 구성
    pairs = FireFlowVisualizer.build_pairs(input_dir, swir_key="sw038", tir_key="ir112")

    if not pairs:
        # 사용자가 파일명이 다른 경우를 위해 힌트 출력
        nc_files = list(input_dir.glob("*.nc"))
        print(f"오류: SW038/IR112 매칭 pair를 만들지 못했습니다.")
        print(f"  - input_dir 내 .nc 파일 수: {len(nc_files)}")
        print("  - 파일명에 'sw038'와 'ir112' 및 12자리 timestamp(YYYYMMDDHHMM)가 포함되어야 합니다.")
        return

    print(f"발견된 SW038/IR112 pair: {len(pairs)}개")
    print(f"Optical Flow 방법: {args.flow_method}")
    print(f"시간 간격: {args.time_delta}분")
    print(f"conversion_table: {args.conversion_table_dir.resolve()}")

    # 처리 및 시각화
    visualizer = FireFlowVisualizer(
        flow_method=args.flow_method,
        conversion_table_dir=args.conversion_table_dir
    )
    visualizer.process_and_visualize(
        pairs=pairs,
        time_delta_minutes=args.time_delta,
        output_dir=args.output_dir,
        max_frames=args.max_frames
    )

    print(f"\n완료! 결과는 {args.output_dir}에 저장되었습니다.")


if __name__ == '__main__':
    main()
