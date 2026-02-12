#!/usr/bin/env python3
"""
천리안위성 2A호 산불탐지 알고리즘 + Optical Flow 시각화 (개선 버전)
Based on GK2A FF Algorithm ATBD v1.1

주요 개선사항:
1. 오탐지 제거 알고리즘 완전 구현
2. ImprovedFireDetector 사용
3. 단계별 결과 시각화 강화
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import cv2
from typing import Dict, Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import re
from datetime import datetime, timedelta

# 개선된 산불탐지 알고리즘
from m2_fire_detection_improved import ImprovedFireDetector

# GK2A L1B reader
from m2_gk2a_reader import batch_read_channels


class OpticalFlowCalculator:
    """Optical Flow 계산 (기존 코드 재사용)"""
    
    METHODS = {
        'farneback': 'Farneback (Dense)',
        'lucaskanade': 'Lucas-Kanade (Sparse)',
        'lucaskanade_pyr': 'Lucas-Kanade Pyramidal (Sparse)',
    }
    
    def __init__(self, method: str = 'farneback'):
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}. Choose from {list(self.METHODS.keys())}")
        self.method = method
    
    def calculate(self, 
                  prev_frame: np.ndarray,
                  curr_frame: np.ndarray,
                  prev_fire_mask: Optional[np.ndarray] = None,
                  sample_step: int = 20,
                  max_points: int = 800,
                  feature_max_corners: int = 400) -> Dict:
        
        prev_u8 = self._normalize_to_uint8(prev_frame)
        curr_u8 = self._normalize_to_uint8(curr_frame)
        
        if self.method == 'farneback':
            return self._farneback(prev_u8, curr_u8, prev_fire_mask, sample_step, max_points)
        elif self.method in ['lucaskanade', 'lucaskanade_pyr']:
            return self._lucas_kanade(
                prev_u8, curr_u8, prev_fire_mask,
                use_pyramid=(self.method == 'lucaskanade_pyr'),
                max_corners=feature_max_corners
            )
    
    def _normalize_to_uint8(self, frame: np.ndarray) -> np.ndarray:
        if frame.dtype == np.uint8:
            return frame
        vmin, vmax = np.nanpercentile(frame[np.isfinite(frame)], [1, 99])
        normalized = np.clip((frame - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255)
        return normalized.astype(np.uint8)
    
    def _farneback(self, prev: np.ndarray, curr: np.ndarray,
                   prev_fire_mask: Optional[np.ndarray],
                   sample_step: int, max_points: int) -> Dict:
        
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr,
            flow=None, pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        angle = np.arctan2(flow[..., 1], flow[..., 0])
        
        result = {
            'kind': 'dense',
            'flow': flow,
            'magnitude': magnitude,
            'angle': angle,
            'name': self.METHODS[self.method],
            'mask_basis': 'none'
        }
        
        if prev_fire_mask is not None and np.any(prev_fire_mask):
            sparse_sample = self._sample_from_fire_mask(
                flow, prev_fire_mask, sample_step, max_points
            )
            result['sparse_sample'] = sparse_sample
            result['mask_basis'] = 'prev_fire'
        
        return result
    
    def _lucas_kanade(self, prev: np.ndarray, curr: np.ndarray,
                      prev_fire_mask: Optional[np.ndarray],
                      use_pyramid: bool, max_corners: int) -> Dict:
        
        if prev_fire_mask is not None and np.any(prev_fire_mask):
            mask_u8 = (prev_fire_mask > 0).astype(np.uint8) * 255
            mask_basis = 'prev_fire'
        else:
            mask_u8 = None
            mask_basis = 'goodFeaturesToTrack'
        
        corners = cv2.goodFeaturesToTrack(
            prev, maxCorners=max_corners, qualityLevel=0.01,
            minDistance=7, mask=mask_u8
        )
        
        if corners is None or len(corners) == 0:
            return {
                'kind': 'sparse',
                'flow': None,
                'points_old': None,
                'points_new': None,
                'name': self.METHODS[self.method],
                'mask_basis': mask_basis
            }
        
        if use_pyramid:
            points_new, status, _ = cv2.calcOpticalFlowPyrLK(
                prev, curr, corners, None,
                winSize=(21, 21), maxLevel=3
            )
        else:
            points_new, status, _ = cv2.calcOpticalFlowPyrLK(
                prev, curr, corners, None,
                winSize=(15, 15), maxLevel=0
            )
        
        good_old = corners[status == 1]
        good_new = points_new[status == 1]
        
        return {
            'kind': 'sparse',
            'flow': None,
            'points_old': good_old.reshape(-1, 2),
            'points_new': good_new.reshape(-1, 2),
            'name': self.METHODS[self.method],
            'mask_basis': mask_basis
        }
    
    def _sample_from_fire_mask(self, flow: np.ndarray, fire_mask: np.ndarray,
                               step: int, max_points: int) -> Dict:
        
        ys, xs = np.where(fire_mask)
        if len(ys) == 0:
            return {'points_old': None, 'points_new': None}
        
        indices = np.arange(0, len(ys), step)
        if len(indices) > max_points:
            indices = np.random.choice(indices, max_points, replace=False)
        
        points_old = []
        points_new = []
        
        for idx in indices:
            y, x = ys[idx], xs[idx]
            if 0 <= y < flow.shape[0] and 0 <= x < flow.shape[1]:
                dx, dy = flow[y, x]
                points_old.append([x, y])
                points_new.append([x + dx, y + dy])
        
        return {
            'points_old': np.array(points_old) if points_old else None,
            'points_new': np.array(points_new) if points_new else None
        }


class ImprovedFireFlowVisualizer:
    """개선된 산불탐지 + Optical Flow 시각화"""
    
    def __init__(self,
                 flow_method: str = 'farneback',
                 conversion_table_dir: Optional[Path] = None,
                 dense_sample_step: int = 20,
                 dense_max_points: int = 800,
                 feature_max_corners: int = 400,
                 enable_topo_correction: bool = False):
        
        self.fire_detector = ImprovedFireDetector(
            median_filter_size=7,
            enable_topo_correction=enable_topo_correction
        )
        
        self.flow_calculator = OpticalFlowCalculator(method=flow_method)
        self.conversion_table_dir = conversion_table_dir or Path('./conversion_table')
        
        self.dense_sample_step = dense_sample_step
        self.dense_max_points = dense_max_points
        self.feature_max_corners = feature_max_corners
        
        self._prev_data = None
        self._prev_fire_result = None
        self._frame_cache = {}
        self._cache_size = 10
    
    @staticmethod
    def build_pairs(input_dir: Path, swir_key: str = "sw038", tir_key: str = "ir112") -> List[Dict]:
        """SW038 + IR112 + VIS/NIR 파일 매칭"""
        nc_files = list(input_dir.glob("*.nc"))
        
        def extract_timestamp(fname: str) -> Optional[str]:
            m = re.search(r'(\d{12})\.nc$', fname)
            return m.group(1) if m else None
        
        ts_to_files = {}
        for f in nc_files:
            ts = extract_timestamp(f.name)
            if not ts:
                continue
            
            fname_lower = f.name.lower()
            
            if ts not in ts_to_files:
                ts_to_files[ts] = {}
            
            if swir_key in fname_lower:
                ts_to_files[ts]['swir'] = f
            elif tir_key in fname_lower:
                ts_to_files[ts]['tir'] = f
            elif 'vi006' in fname_lower or 'vi004' in fname_lower:
                ts_to_files[ts]['vis'] = f
            elif 'vi008' in fname_lower:
                ts_to_files[ts]['nir'] = f
            elif 'nr013' in fname_lower:
                ts_to_files[ts]['swir_ref'] = f
        
        pairs = []
        for ts, files in sorted(ts_to_files.items()):
            if 'swir' in files and 'tir' in files:
                try:
                    dt = datetime.strptime(ts, "%Y%m%d%H%M")
                    pairs.append({
                        'timestamp': dt,
                        'swir_file': files['swir'],
                        'tir_file': files['tir'],
                        'vis_file': files.get('vis'),
                        'nir_file': files.get('nir'),
                        'swir_ref_file': files.get('swir_ref')
                    })
                except:
                    continue
        
        return pairs
    
    def process_and_visualize(self,
                             pairs: List[Dict],
                             time_delta_minutes: int = 2,
                             output_dir: Path = Path('./output'),
                             max_frames: Optional[int] = None):
        
        output_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\n{'='*70}")
        print(f"개선된 산불탐지 + Optical Flow 시각화 시작")
        print(f"  총 {len(pairs)}개 프레임")
        print(f"  Optical Flow 시간 간격: {time_delta_minutes}분")
        print(f"  산불탐지: 오탐지 제거 알고리즘 적용")
        print(f"{'='*70}\n")
        
        if max_frames:
            pairs = pairs[:max_frames]
        
        for idx, pair in enumerate(pairs):
            print(f"\n[{idx+1}/{len(pairs)}] {pair['timestamp'].strftime('%Y-%m-%d %H:%M')}")
            
            # 현재 프레임 읽기
            curr_data = self._read_pair(pair)
            if curr_data is None:
                continue

            # ===== 2분 전 프레임(안정성/stability용) =====
            prev_fire_mask = None
            prev_data = None
            prev_fire_result = None

            prev_timestamp = pair['timestamp'] - timedelta(minutes=time_delta_minutes)
            prev_pair = self._find_pair_by_time(pairs, prev_timestamp)

            if prev_pair is not None:
                prev_data = self._read_pair(prev_pair)
                if prev_data is not None:
                    # 이전 프레임은 prev_fire_mask가 없으므로 fire_mask는 0일 수 있음.
                    # 대신 fire_mask_raw를 stability 기준으로 사용.
                    prev_fire_result = self._detect_fire(prev_data, prev_fire_mask=None)
                    prev_fire_mask = prev_fire_result.get('fire_mask_raw', prev_fire_result.get('fire_mask'))

            # ===== 현재 프레임 산불탐지: prev_fire_mask로 stability 적용 =====
            curr_fire_result = self._detect_fire(curr_data, prev_fire_mask=prev_fire_mask)

            # ===== Optical Flow =====
            flow_result = None
            if prev_data is not None and prev_fire_result is not None:
                prev_fire_for_flow = prev_fire_result.get('fire_mask_raw', prev_fire_result.get('fire_mask'))
                flow_result = self.flow_calculator.calculate(
                    prev_frame=prev_data['btd'],
                    curr_frame=curr_data['btd'],
                    prev_fire_mask=prev_fire_for_flow,
                    sample_step=self.dense_sample_step,
                    max_points=self.dense_max_points,
                    feature_max_corners=self.feature_max_corners
                )

            # 시각화
            output_path = output_dir / f"fire_flow_{pair['timestamp'].strftime('%Y%m%d_%H%M')}.png"
            self._create_visualization(
                curr_data, curr_fire_result, flow_result,
                output_path, time_delta_minutes
            )
            
            print(f"  ✓ 저장: {output_path.name}")
        
        print(f"\n{'='*70}")
        print(f"완료! 총 {len(pairs)}개 프레임 처리")
        print(f"결과: {output_dir.resolve()}")
        print(f"{'='*70}")
    
    def _find_pair_by_time(self, pairs: List[Dict], target_time: datetime) -> Optional[Dict]:
        for p in pairs:
            if p['timestamp'] == target_time:
                return p
        return None
    
    def _read_pair(self, pair: Dict) -> Optional[Dict]:
        """SW038 + IR112 + VIS/NIR 읽기"""
        ts = pair['timestamp']
        key = ts.strftime("%Y%m%d%H%M")
        
        if key in self._frame_cache:
            return self._frame_cache[key]
        
        try:
            file_dict = {
                'sw038': pair['swir_file'],
                'ir112': pair['tir_file']
            }
            
            # VIS/NIR 추가 (있으면)
            if pair.get('vis_file'):
                file_dict['vi006'] = pair['vis_file']
            if pair.get('nir_file'):
                file_dict['vi008'] = pair['nir_file']
            if pair.get('swir_ref_file'):
                file_dict['nr013'] = pair['swir_ref_file']
            
            data = batch_read_channels(
                file_dict,
                conversion_table_dir=self.conversion_table_dir
            )

            lat = data.get('lat')
            lon = data.get('lon')
            
            swir_bt = data.get('sw038')
            tir_bt = data.get('ir112')
            
            if swir_bt is None or tir_bt is None:
                print(f"  ⚠️ SW038/IR112 데이터 없음")
                return None
            
            # 크기 맞추기
            if swir_bt.shape != tir_bt.shape:
                h = min(swir_bt.shape[0], tir_bt.shape[0])
                w = min(swir_bt.shape[1], tir_bt.shape[1])
                swir_bt = swir_bt[:h, :w]
                tir_bt = tir_bt[:h, :w]
            else:
                h, w = swir_bt.shape

            def _crop(arr):
                if arr is None:
                    return None
                return arr[:h, :w]

            lat = _crop(lat)
            lon = _crop(lon)
            vis_ref = _crop(data.get('vi006'))
            nir_ref = _crop(data.get('vi008'))
            swir_ref = _crop(data.get('nr013'))

            # BTD 계산
            btd = swir_bt - tir_bt
            
            out = {
                'swir_bt': swir_bt.astype(np.float32),
                'tir_bt': tir_bt.astype(np.float32),
                'btd': btd.astype(np.float32),
                'vis_ref': vis_ref,
                'nir_ref': nir_ref,
                'swir_ref': swir_ref,
                'filename': f"{pair['swir_file'].name}",
                'time': ts,
                'lat': lat,
                'lon': lon
            }
            
            # 캐시 저장
            self._frame_cache[key] = out
            if len(self._frame_cache) > self._cache_size:
                oldest = sorted(self._frame_cache.keys())[0]
                if oldest != key:
                    self._frame_cache.pop(oldest, None)
            
            return out
        
        except Exception as e:
            print(f"  ⚠️ 읽기 오류: {e}")
            return None
    
    def _detect_fire(self, data: Dict, prev_fire_mask: Optional[np.ndarray] = None) -> Dict:
        """ATBD 기반 산불탐지 (SZA + 2분 안정성 포함)"""

        sza = None
        if data.get('lat') is not None and data.get('lon') is not None and data.get('time') is not None:
            try:
                sza = self.fire_detector.compute_sza(data['time'], data['lat'], data['lon'])
            except Exception:
                sza = None

        result = self.fire_detector.detect_fire(
            swir_bt=data['swir_bt'],
            tir_bt=data['tir_bt'],
            vis_ref=data.get('vis_ref'),
            nir_ref=data.get('nir_ref'),
            swir_ref=data.get('swir_ref'),
            sza=sza,
            cloud_mask=None,  # L2 CLD 산출물 연동 시 연결
            land_mask=None,
            dem=None,
            prev_fire_mask=prev_fire_mask
        )

        # BTD 추가
        result['btd'] = data['btd']

        return result


    def _create_visualization(self,
                                data: Dict,
                                fire_result: Dict,
                                flow_result: Optional[Dict],
                                output_path: Path,
                                time_delta: int):
            """6패널 시각화: 채널 + 산불탐지 단계 + Optical Flow"""
            
            fig = plt.figure(figsize=(18, 12))
            gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
            
            # ===== Row 1: 채널 데이터 =====
            
            # 1. SW038
            ax1 = fig.add_subplot(gs[0, 0])
            im1 = ax1.imshow(data['swir_bt'], cmap='hot', vmin=250, vmax=350)
            ax1.set_title('Ch07 - SW038 (3.83μm)\nBrightness Temperature', fontsize=11)
            plt.colorbar(im1, ax=ax1, label='Temperature (K)', fraction=0.046)
            
            # 2. IR112
            ax2 = fig.add_subplot(gs[0, 1])
            im2 = ax2.imshow(data['tir_bt'], cmap='coolwarm', vmin=250, vmax=320)
            ax2.set_title('Ch14 - IR112 (11.2μm)\nBrightness Temperature', fontsize=11)
            plt.colorbar(im2, ax=ax2, label='Temperature (K)', fraction=0.046)
            
            # 3. BTD
            ax3 = fig.add_subplot(gs[0, 2])
            im3 = ax3.imshow(fire_result['btd'], cmap='RdYlBu_r', vmin=-10, vmax=30)
            ax3.set_title('BTD (SW038 - IR112)', fontsize=11)
            plt.colorbar(im3, ax=ax3, label='Temperature Diff (K)', fraction=0.046)
            
            # ===== Row 2: 산불탐지 결과 + Optical Flow =====
            
            # 4. 산불탐지 단계
            ax4 = fig.add_subplot(gs[1, 0])
            
            # 단계별 마스크를 다른 색으로 표시
            composite = np.zeros((*fire_result['fire_mask'].shape, 3), dtype=np.uint8)
            
            # 배경: BTD (회색조)
            btd_norm = np.clip((fire_result['btd'] + 10) / 40 * 100, 0, 100).astype(np.uint8)
            composite[:, :, 0] = btd_norm
            composite[:, :, 1] = btd_norm
            composite[:, :, 2] = btd_norm
            
            # 산불후보: 노란색
            pot_mask = fire_result['pot_fire'].astype(bool)
            composite[pot_mask] = [255, 255, 0]
            
            # Context Test 통과: 주황색
            context_mask = fire_result['context_fire'].astype(bool)
            composite[context_mask] = [255, 165, 0]
            
            # 구름 오탐지 제거: 파란색
            cloud_rej = fire_result['rejected_cloud'].astype(bool)
            composite[cloud_rej] = [0, 100, 255]
            
            # 도심지 오탐지 제거: 보라색
            urban_rej = fire_result['rejected_urban'].astype(bool)
            composite[urban_rej] = [200, 0, 255]
            
            # 최종 산불: 빨간색
            fire_mask = fire_result['fire_mask'].astype(bool)
            composite[fire_mask] = [255, 0, 0]
            
            ax4.imshow(composite)
            ax4.set_title(
                f"Wildfire Detection Steps\n"
                f"Candidate:{fire_result['n_pot_fire']} | "
                f"🟠Context:{fire_result['n_context_fire']}\n"
                f"🔵Cloud Rejected:{fire_result['n_rejected_cloud']} | "
                f"🟣Urban Rejected:{fire_result['n_rejected_urban']} | "
                f"🔴Final:{fire_result['n_final_fire']}",
                fontsize=10
            )
            
            # 범례 추가
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='yellow', label=f"Candidate ({fire_result['n_pot_fire']})"),
                Patch(facecolor='orange', label=f"Context ({fire_result['n_context_fire']})"),
                Patch(facecolor='blue', label=f"Cloud Rejected ({fire_result['n_rejected_cloud']})"),
                Patch(facecolor='purple', label=f"Urban Rejected ({fire_result['n_rejected_urban']})"),
                Patch(facecolor='red', label=f"Final Fire ({fire_result['n_final_fire']})")
            ]
            ax4.legend(handles=legend_elements, loc='upper right', fontsize=8)
            
            # 5. 최종 산불 (확대)
            ax5 = fig.add_subplot(gs[1, 1])
            ax5.imshow(fire_result['btd'], cmap='gray', alpha=0.7)
            
            fire_y, fire_x = np.where(fire_result['fire_mask'])
            if fire_y.size > 0:
                ax5.scatter(fire_x, fire_y, c='red', s=20, marker='x', linewidths=2, label='Fire')
                ax5.legend(loc='upper right')
            
            ax5.set_title(f"Final Fire Pixels\nCount:{fire_result['n_final_fire']}", fontsize=11)
            
            # 6. Optical Flow
            ax6 = fig.add_subplot(gs[1, 2])
            
            if flow_result is not None and flow_result.get('flow') is not None:
                if flow_result.get('kind') == 'sparse':
                    ax6.imshow(fire_result['btd'], cmap='gray', alpha=0.7)
                    
                    points_old = flow_result.get('points_old')
                    points_new = flow_result.get('points_new')
                    
                    if points_old is not None and points_new is not None:
                        for (x0, y0), (x1, y1) in zip(points_old, points_new):
                            ax6.arrow(x0, y0, x1-x0, y1-y0,
                                    head_width=3, head_length=3,
                                    fc='lime', ec='lime', alpha=0.8, linewidth=1.5)
                    
                    title = f"Optical Flow ({flow_result.get('name', 'Sparse')})\n" \
                            f"vs. {time_delta} min earlier | {len(points_old) if points_old is not None else 0}개 벡터"
                else:
                    # Dense flow
                    flow = flow_result['flow']
                    mag = flow_result['magnitude']
                    angle = flow_result['angle']
                    
                    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
                    hsv[..., 0] = angle * 180 / np.pi / 2
                    hsv[..., 1] = 255
                    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                    
                    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                    ax6.imshow(rgb)
                    
                    # 샘플 벡터 표시
                    sample = flow_result.get('sparse_sample')
                    if sample and sample.get('points_old') is not None:
                        for (x0, y0), (x1, y1) in zip(sample['points_old'], sample['points_new']):
                            ax6.arrow(x0, y0, (x1-x0)*3, (y1-y0)*3,
                                    head_width=3, head_length=3,
                                    fc='white', ec='white', alpha=0.8, linewidth=1.5)
                    
                    title = f"Optical Flow ({flow_result.get('name', 'Dense')})\n" \
                            f"vs. {time_delta} min earlier"
                
                ax6.set_title(title, fontsize=11)
            else:
                ax6.imshow(fire_result['btd'], cmap='gray')
                ax6.set_title('Optical Flow\n(No previous frame)', fontsize=11)
            
            # 전체 제목
            fig.suptitle(
                f"GK2A Wildfire Detection (Improved) + Optical Flow\n"
                f"{data['filename']} | {data['time'].strftime('%Y-%m-%d %H:%M')}",
                fontsize=14, fontweight='bold'
            )
            
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='천리안위성 2A호 산불탐지 (개선 버전) + Optical Flow'
    )
    parser.add_argument('--input-dir', type=Path, default=Path('./files'),
                       help='NetCDF 파일 위치 (기본값: ./files)')
    parser.add_argument('--output-dir', type=Path, default=Path('./output_improved'),
                       help='저장 위치 (기본값: ./output_improved)')
    parser.add_argument('--conversion-dir', type=Path, default=Path('./conversion_table'),
                       help='Conversion table 위치 (기본값: ./conversion_table)')
    
    parser.add_argument('--flow-method', type=str, default='farneback',
                       choices=list(OpticalFlowCalculator.METHODS.keys()),
                       help='Optical Flow 방법')
    parser.add_argument('--dense-sample-step', type=int, default=20)
    parser.add_argument('--dense-max-points', type=int, default=800)
    parser.add_argument('--feature-max-corners', type=int, default=400)
    
    parser.add_argument('--time-delta', type=int, default=2,
                       help='시간 간격 (분, 기본값: 2)')
    parser.add_argument('--max-frames', type=int, default=None)
    parser.add_argument('--enable-topo', action='store_true',
                       help='고도영향 저감 활성화')
    
    args = parser.parse_args()
    
    if not args.input_dir.exists():
        print(f"❌ 입력 디렉토리 없음: {args.input_dir}")
        return
    
    pairs = ImprovedFireFlowVisualizer.build_pairs(args.input_dir)
    
    if not pairs:
        print("❌ SW038/IR112 매칭 pair 없음")
        return
    
    print(f"\n{'='*70}")
    print(f"GK2A 산불탐지 (개선 버전) + Optical Flow")
    print(f"{'='*70}")
    print(f"입력 디렉토리: {args.input_dir}")
    print(f"출력 디렉토리: {args.output_dir}")
    print(f"Conversion Table: {args.conversion_dir}")
    print(f"발견된 pair: {len(pairs)}개")
    print(f"Optical Flow: {args.flow_method}")
    print(f"시간 간격: {args.time_delta}분")
    print(f"고도보정: {'활성화' if args.enable_topo else '비활성화'}")
    print(f"{'='*70}")
    
    visualizer = ImprovedFireFlowVisualizer(
        flow_method=args.flow_method,
        conversion_table_dir=args.conversion_dir,
        dense_sample_step=args.dense_sample_step,
        dense_max_points=args.dense_max_points,
        feature_max_corners=args.feature_max_corners,
        enable_topo_correction=args.enable_topo
    )
    
    visualizer.process_and_visualize(
        pairs=pairs,
        time_delta_minutes=args.time_delta,
        output_dir=args.output_dir,
        max_frames=args.max_frames
    )
    
    print(f"\n✅ 완료! 결과: {args.output_dir.resolve()}")


if __name__ == '__main__':
    main()
