#!/usr/bin/env python3
"""
천리안위성 2A호 Level 1B NetCDF 파일 읽기 및 전처리
"""

import numpy as np
import netCDF4 as nc
from pathlib import Path
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class GK2AReader:
    """천리안위성 2A호 L1B 자료 읽기"""
    
    # Conversion table 경로 (필요시 수정)
    CONVERSION_TABLE_DIR = Path('./conversion_table')
    
    def __init__(self, conversion_table_dir: Optional[Path] = None):
        """
        Args:
            conversion_table_dir: Conversion table 디렉토리
        """
        if conversion_table_dir is not None:
            self.CONVERSION_TABLE_DIR = conversion_table_dir
    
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
                channel = metadata.get('channel_name', 'UNKNOWN')
                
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
                physical_values = conversion_table[pixel_values]
                print(f"  → {channel} {unit} 변환 완료 (range: {physical_values.min():.2f} ~ {physical_values.max():.2f})")
                return physical_values
            except Exception as e:
                print(f"  경고: Conversion table 읽기 실패 ({ct_file.name}): {e}")
        else:
            print(f"  경고: Conversion table 없음 ({ct_file.name}), DN 값 사용")
        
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


def create_sample_conversion_table():
    """
    샘플 Conversion Table 생성 (실제 값은 매뉴얼의 Table 참조)
    """
    output_dir = Path('./conversion_table')
    output_dir.mkdir(exist_ok=True)
    
    print("샘플 Conversion Table 생성 중...")
    
    # SW038 (14 bits, 0-16383)
    # 간단한 선형 변환: DN → BT (200K ~ 400K)
    sw038_bt = np.linspace(200, 400, 2**14)
    np.savetxt(output_dir / 'SW038_con_bt.txt', sw038_bt, fmt='%.6f')
    print(f"  생성: SW038_con_bt.txt (14-bit, {len(sw038_bt)} values)")
    
    # IR112 (13 bits, 0-8191)
    ir112_bt = np.linspace(200, 320, 2**13)
    np.savetxt(output_dir / 'IR112_con_bt.txt', ir112_bt, fmt='%.6f')
    print(f"  생성: IR112_con_bt.txt (13-bit, {len(ir112_bt)} values)")
    
    # VI006 (12 bits, 0-4095)
    vi006_alb = np.linspace(0, 1.5, 2**12)
    np.savetxt(output_dir / 'VI006_con_alb.txt', vi006_alb, fmt='%.6f')
    print(f"  생성: VI006_con_alb.txt (12-bit, {len(vi006_alb)} values)")
    
    print(f"\n완료! Conversion table 저장: {output_dir}")
    print("주의: 이것은 샘플입니다. 실제 값은 GK2A 공식 문서를 참조하세요.")


if __name__ == '__main__':
    # 샘플 Conversion Table 생성
    create_sample_conversion_table()
    
    # 사용 예제
    print("\n" + "="*60)
    print("사용 예제:")
    print("="*60)
    
    example_code = """
# 단일 파일 읽기
from gk2a_reader import GK2AReader

reader = GK2AReader(conversion_table_dir=Path('./conversion_table'))
data = reader.read_l1b_file(Path('gk2a_ami_le1b_sw038_fd020ge_202301010300.nc'))

print(f"Channel: {data['channel']}")
print(f"Shape: {data['data'].shape}")
print(f"Range: {data['data'].min():.2f} ~ {data['data'].max():.2f}")

# 다중 채널 읽기
from gk2a_reader import batch_read_channels

files = {
    'SW038': Path('gk2a_ami_le1b_sw038_fd020ge_202301010300.nc'),
    'IR112': Path('gk2a_ami_le1b_ir112_fd020ge_202301010300.nc'),
    'VI006': Path('gk2a_ami_le1b_vi006_fd005ge_202301010300.nc')
}

result = batch_read_channels(files, conversion_table_dir=Path('./conversion_table'))

print(f"SW038 BT: {result['sw038'].shape}")
print(f"IR112 BT: {result['ir112'].shape}")
print(f"BTD: {result['btd'].shape}")
"""
    print(example_code)
