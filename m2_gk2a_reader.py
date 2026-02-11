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



def latlon_from_lincol_geos(resolution, line, column):
    degtorad = np.pi / 180.0

    if resolution == 0.5:
        COFF, CFAC = 11000.5, 8.170135561335742e7
        LOFF, LFAC = 11000.5, 8.170135561335742e7
    elif resolution == 1.0:
        COFF, CFAC = 5500.5, 4.0850677806678705e7
        LOFF, LFAC = 5500.5, 4.0850677806678705e7
    else:  # 2.0 km
        COFF, CFAC = 2750.5, 2.0425338903339352e7
        LOFF, LFAC = 2750.5, 2.0425338903339352e7

    sub_lon = 128.2 * degtorad

    x = degtorad * ((column - COFF) * 2**16 / CFAC)
    y = degtorad * ((line - LOFF) * 2**16 / LFAC)

    Sd = np.sqrt(
        (42164.0 * np.cos(x) * np.cos(y))**2
        - (np.cos(y)**2 + 1.006739501 * np.sin(y)**2) * 1737122264
    )
    Sn = (
        42164.0 * np.cos(x) * np.cos(y) - Sd
    ) / (np.cos(y)**2 + 1.006739501 * np.sin(y)**2)

    S1 = 42164.0 - Sn * np.cos(x) * np.cos(y)
    S2 = Sn * np.sin(x) * np.cos(y)
    S3 = -Sn * np.sin(y)

    Sxy = np.sqrt(S1**2 + S2**2)

    lon = (np.arctan2(S2, S1) + sub_lon) / degtorad
    lat = np.arctan(1.006739501 * S3 / Sxy) / degtorad

    return lat, lon



class GK2AReader:
    """천리안위성 2A호 L1B 자료 읽기"""
    
    # Conversion table 경로
    CONVERSION_TABLE_DIR = Path('./conversion_table')
    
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
        
        예: 'gk2aamile1bsw038ko020lc202503221440.nc' → 'sw038'
        """
        for pattern, channel_name in self.CHANNEL_PATTERNS.items():
            if re.search(pattern, filename):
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
                'channel': 채널명 (예: 'sw038'),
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
        - vi004, vi005, nr016: 11 bits
        - vi006, nr013, wv063: 12 bits
        - sw038: 14 bits
        - Others: 13 bits
        """
        # 채널별 bit mask 결정
        if channel in ['vi004', 'vi005', 'nr016']:
            mask = 0b0000011111111111  # 11 bits
        elif channel in ['vi006', 'nr013', 'wv063']:
            mask = 0b0000111111111111  # 12 bits
        elif channel == 'sw038':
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
        if channel.startswith('vi') or channel.startswith('nr'):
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
    
    def _calculate_latlon(self, ds, metadata):
        """
        GK2A GEOS projection → lat/lon
        (공식 sample_code2 기반)
        """
        n_cols = metadata.get('number_of_columns')
        n_lines = metadata.get('number_of_lines')

        if n_cols is None or n_lines is None:
            return None, None

        # 해상도 판별 (column 수 기준)
        if n_cols >= 22000:
            resolution = 0.5
        elif n_cols >= 11000:
            resolution = 1.0
        else:
            resolution = 2.0

        cols = np.arange(n_cols, dtype=np.float32)
        lines = np.arange(n_lines, dtype=np.float32)
        col_grid, line_grid = np.meshgrid(cols, lines)

        lat, lon = latlon_from_lincol_geos(
            resolution,
            line_grid,
            col_grid
        )

        return lat, lon



def batch_read_channels(file_dict: Dict[str, Path],
                       conversion_table_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    """
    여러 채널 파일을 한번에 읽기
    
    Args:
        file_dict: {'sw038': Path, 'ir112': Path, 'vi006': Path, ...}
        conversion_table_dir: Conversion table 디렉토리
        
    Returns:
        dict: {
            'sw038': 2D array (밝기온도),
            'ir112': 2D array (밝기온도),
            'vi006': 2D array (반사율),
            'vi008': 2D array (반사율),
            'btd': 2D array (sw038 - ir112),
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
            result[channel_key] = data_dict['data']
            
            if metadata is None:
                metadata = data_dict['metadata']
                result['lat'] = data_dict['lat']
                result['lon'] = data_dict['lon']
    
    # BTD 계산 (sw038 - ir112)
    if 'sw038' in result and 'ir112' in result:
        result['btd'] = result['sw038'] - result['ir112']
        print(f"\nBTD 계산 완료 (range: {result['btd'].min():.2f} ~ {result['btd'].max():.2f})")
    
    result['metadata'] = metadata
    
    return result


if __name__ == '__main__':
    # 테스트 코드
    required = [
        GK2AReader.CONVERSION_TABLE_DIR / 'sw038_con_bt.txt',
        GK2AReader.CONVERSION_TABLE_DIR / 'ir112_con_bt.txt',
        GK2AReader.CONVERSION_TABLE_DIR / 'vi006_con_alb.txt',
        GK2AReader.CONVERSION_TABLE_DIR / 'vi008_con_alb.txt',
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
