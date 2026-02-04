#!/usr/bin/env python3
"""
천리안위성 2A호 Level 1B NetCDF 파일 읽기 및 전처리 (개선 버전)
"""

import numpy as np
import netCDF4 as nc
from pathlib import Path
from typing import Dict, Optional, Tuple
import warnings
import re
warnings.filterwarnings('ignore')


class GK2AReader:
    """천리안위성 2A호 L1B 자료 읽기"""
    
    # Conversion table 경로
    CONVERSION_TABLE_DIR = Path('./conversion_table')
    
    # 채널명 매핑 (파일명 패턴 → 표준 채널명)
    CHANNEL_PATTERNS = {
        r'vi004': 'VI004',
        r'vi005': 'VI005',
        r'vi006': 'VI006',
        r'vi008': 'VI008',
        r'nr013': 'NR013',
        r'nr016': 'NR016',
        r'sw038': 'SW038',
        r'wv063': 'WV063',
        r'wv069': 'WV069',
        r'wv073': 'WV073',
        r'ir087': 'IR087',
        r'ir096': 'IR096',
        r'ir105': 'IR105',
        r'ir112': 'IR112',
        r'ir123': 'IR123',
        r'ir133': 'IR133',
    }
    
    def __init__(self, conversion_table_dir: Optional[Path] = None):
        """
        Args:
            conversion_table_dir: Conversion table 디렉토리
        """
        if conversion_table_dir is not None:
            self.CONVERSION_TABLE_DIR = conversion_table_dir
    
    def _extract_channel_from_filename(self, filename: str) -> Optional[str]:
        """
        파일명에서 채널명 추출
        
        예: 'gk2aamile1bsw038ko020lc202503221440.nc' → 'SW038'
        """
        filename_lower = filename.lower()
        
        for pattern, channel_name in self.CHANNEL_PATTERNS.items():
            if re.search(pattern, filename_lower):
                return channel_name
        
        return None
    
    def read_l1b_file(self, nc_file: Path, 
                     apply_dqf: bool = True,
                     convert_to_physical: bool = True) -> Optional[Dict]:
        """
        L1B NetCDF 파일 읽기
        
        Args:
            nc_file: NetCDF 파일 경로
            apply_dqf: DQF(Data Quality Flag) 적용 여부
            convert_to_physical: 물리값 변환 여부
            
        Returns:
            dict: {
                'data': 밝기온도 또는 반사율 (2D array),
                'channel': 채널명 (예: 'SW038'),
                'lat': 위도 (2D array, 옵션),
                'lon': 경도 (2D array, 옵션),
                'time': 관측시각,
                'metadata': Global Attributes
            }
        """
        try:
            with nc.Dataset(nc_file, 'r') as ds:
                # 메타데이터 읽기
                metadata = self._read_metadata(ds)
                
                # ✅ 개선: 여러 방법으로 채널명 추출 시도
                channel = None
                
                # 1) 메타데이터에서 추출
                for attr_name in ['channel_name', 'channel', 'band_id', 'band_name']:
                    if attr_name in metadata:
                        channel = str(metadata[attr_name]).upper()
                        break
                
                # 2) 파일명에서 추출
                if channel is None or channel == 'UNKNOWN':
                    channel = self._extract_channel_from_filename(nc_file.name)
                
                # 3) 여전히 없으면 경고
                if channel is None:
                    print(f"  ⚠️ 채널명을 찾을 수 없음: {nc_file.name}")
                    channel = 'UNKNOWN'
                
                # image_pixel_values 읽기
                if 'image_pixel_values' not in ds.variables:
                    print(f"오류: {nc_file.name}에 image_pixel_values가 없습니다.")
                    return None
                
                pixel_values = ds.variables['image_pixel_values'][:].astype(np.int32)
                
                # DQF 처리
                if apply_dqf:
                    pixel_values = self._apply_dqf(pixel_values, channel)
                
                # Bit masking (DQF 비트 제거)
                pixel_values = self._apply_bit_mask(pixel_values, channel)
                
                # 물리값 변환
                if convert_to_physical:
                    data = self._convert_to_physical(pixel_values, channel, metadata)
                else:
                    data = pixel_values.astype(np.float32)
                
                # 위경도 계산 (옵션)
                lat, lon = self._calculate_latlon(ds, metadata)
                
                return {
                    'data': data,
                    'channel': channel,
                    'lat': lat,
                    'lon': lon,
                    'time': metadata.get('observation_start_time'),
                    'scene_time': metadata.get('scene_acquisition_time'),
                    'metadata': metadata,
                    'filename': nc_file.name
                }
                
        except Exception as e:
            print(f"오류: {nc_file.name} 읽기 실패 - {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _read_metadata(self, ds: nc.Dataset) -> Dict:
        """Global Attributes 읽기"""
        metadata = {}
        for attr in ds.ncattrs():
            metadata[attr] = getattr(ds, attr)
        
        # Variable attributes 추가
        if 'image_pixel_values' in ds.variables:
            var = ds.variables['image_pixel_values']
            for attr in var.ncattrs():
                metadata[f'var_{attr}'] = getattr(var, attr)
        
        return metadata
    
    def _apply_dqf(self, pixel_values: np.ndarray, channel: str) -> np.ndarray:
        """
        DQF(Data Quality Flag) 처리
        DQF 값:
          0b00 (0-16383): Good quality
          0b01 (16384-32767): Conditionally usable
          0b10 (32768-49151): Out of scan area
          0b11 (49152-65535): Error
        """
        # Error 픽셀 (49152-65535)을 0으로 설정
        pixel_values[pixel_values > 49151] = 0
        
        # Out of scan area도 제거할지 선택 가능
        # pixel_values[pixel_values > 32767] = 0
        
        return pixel_values
    
    def _apply_bit_mask(self, pixel_values: np.ndarray, channel: str) -> np.ndarray:
        """
        채널별 bit mask 적용
        
        Bit size per pixel (Table 2.11):
        - VI004, VI005, NR016: 11 bits
        - VI006, NR013, WV063: 12 bits
        - SW038: 14 bits
        - Others: 13 bits
        """
        # 채널별 bit mask 결정
        if channel in ['VI004', 'VI005', 'NR016']:
            mask = 0b0000011111111111  # 11 bits
        elif channel in ['VI006', 'NR013', 'WV063']:
            mask = 0b0000111111111111  # 12 bits
        elif channel == 'SW038':
            mask = 0b0011111111111111  # 14 bits
        else:
            mask = 0b0001111111111111  # 13 bits (default)
        
        return np.bitwise_and(pixel_values, mask)
    
    def _convert_to_physical(self, 
                           pixel_values: np.ndarray,
                           channel: str,
                           metadata: Dict) -> np.ndarray:
        """
        픽셀값을 물리값으로 변환
        - 가시/근적외: Albedo (반사율)
        - 적외: Brightness Temperature (밝기온도)
        """
        # Conversion table 파일명 결정
        if channel.startswith('VI') or channel.startswith('NR'):
            # Albedo 변환
            ct_file = self.CONVERSION_TABLE_DIR / f'{channel}_con_alb.txt'
            unit = 'Albedo'
        else:
            # Brightness Temperature 변환
            ct_file = self.CONVERSION_TABLE_DIR / f'{channel}_con_bt.txt'
            unit = 'BT'
        
        # Conversion table 로드
        if ct_file.exists():
            try:
                conversion_table = np.loadtxt(ct_file, dtype=np.float32)
                # 픽셀값을 인덱스로 사용하여 변환
                idx = np.clip(pixel_values, 0, len(conversion_table) - 1)
                physical_values = conversion_table[idx]
                print(f"  → {channel} {unit} 변환 완료 (range: {physical_values.min():.2f} ~ {physical_values.max():.2f})")
                return physical_values
            except Exception as e:
                print(f"  ⚠️ Conversion table 읽기 실패 ({ct_file.name}): {e}")
        else:
            print(f"  ⚠️ Conversion table 없음 ({ct_file.name}), DN 값 사용")
        
        # Conversion table이 없으면 DN 값 반환
        return pixel_values.astype(np.float32)
    
    def _calculate_latlon(self, 
                         ds: nc.Dataset,
                         metadata: Dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        위경도 계산 (GEOS projection)
        
        GEOS projection parameters:
        - sub_longitude: 위성 위치 경도
        - cfac, lfac: scaling factors
        - coff, loff: offsets
        - nominal_satellite_height: 위성 고도
        """
        try:
            # Projection parameters
            sub_lon = metadata.get('sub_longitude', 128.2) * np.pi / 180  # radian
            cfac = metadata.get('cfac')
            lfac = metadata.get('lfac')
            coff = metadata.get('coff')
            loff = metadata.get('loff')
            
            if None in [cfac, lfac, coff, loff]:
                return None, None
            
            # Image dimensions
            n_cols = metadata.get('number_of_columns')
            n_lines = metadata.get('number_of_lines')
            
            if None in [n_cols, n_lines]:
                return None, None
            
            # Column, Line indices
            cols = np.arange(n_cols)
            lines = np.arange(n_lines)
            col_grid, line_grid = np.meshgrid(cols, lines)
            
            # GEOS → Geographic coordinates 변환
            # (간단한 근사식, 정확한 구현은 매뉴얼 참조)
            x = np.deg2rad((col_grid - coff) * (2**16) / cfac)
            y = np.deg2rad((line_grid - loff) * (2**16) / lfac)
            
            # Simplified lat/lon calculation
            # (실제로는 더 복잡한 변환 필요)
            lon = np.rad2deg(x + sub_lon)
            lat = np.rad2deg(y)
            
            return lat, lon
            
        except Exception as e:
            print(f"  경고: 위경도 계산 실패: {e}")
            return None, None


def batch_read_channels(file_dict: Dict[str, Path],
                       conversion_table_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """
    여러 채널 파일을 한번에 읽기
    
    Args:
        file_dict: {'SW038': Path, 'IR112': Path, 'VI006': Path, ...}
        conversion_table_dir: Conversion table 디렉토리
        
    Returns:
        dict: {
            'sw038': 2D array (밝기온도),
            'ir112': 2D array (밝기온도),
            'vi006': 2D array (반사율),
            'btd': 2D array (SW038 - IR112),
            'metadata': dict
        }
    """
    reader = GK2AReader(conversion_table_dir=conversion_table_dir)
    
    result = {}
    metadata = None
    
    for channel_key, nc_file in file_dict.items():
        print(f"\n읽는 중: {nc_file.name}")
        data_dict = reader.read_l1b_file(nc_file)
        
        if data_dict is not None:
            result[channel_key.lower()] = data_dict['data']
            
            if metadata is None:
                metadata = data_dict['metadata']
                result['lat'] = data_dict['lat']
                result['lon'] = data_dict['lon']
    
    # BTD 계산 (SW038 - IR112)
    if 'sw038' in result and 'ir112' in result:
        result['btd'] = result['sw038'] - result['ir112']
        print(f"\nBTD 계산 완료 (range: {result['btd'].min():.2f} ~ {result['btd'].max():.2f})")
    
    result['metadata'] = metadata
    
    return result


if __name__ == '__main__':
    # 테스트 코드
    required = [
        GK2AReader.CONVERSION_TABLE_DIR / 'SW038_con_bt.txt',
        GK2AReader.CONVERSION_TABLE_DIR / 'IR112_con_bt.txt',
        GK2AReader.CONVERSION_TABLE_DIR / 'VI006_con_alb.txt',
    ]

    missing = [p for p in required if not p.exists()]
    if missing:
        print('[ERROR] conversion_table이 없습니다. 아래 파일을 먼저 생성하세요:')
        for p in missing:
            print(f'  - {p}')
        print('\n다음 스크립트로 생성할 수 있습니다:')
        print('  python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table')
        raise SystemExit(1)

    print('✅ conversion_table 확인 완료')
