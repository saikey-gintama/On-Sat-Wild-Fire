#!/usr/bin/env python3
"""
GK2A AMI Conversion Table 추출
Excel 파일에서 채널별 Conversion Table을 텍스트 파일로 추출
"""

import pandas as pd
import numpy as np
from pathlib import Path


def extract_conversion_tables(excel_file: Path, output_dir: Path, lowercase: bool = True):
    """
    Excel 파일에서 Conversion Table 추출
    
    Args:
        excel_file: GK2A AMI Conversion Table Excel 파일
        output_dir: 출력 디렉토리
        lowercase: True면 소문자로 저장 (기본값)
    """
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"📖 Excel 파일 읽는 중: {excel_file.name}")
    
    # Calibration Table 시트 읽기
    df = pd.read_excel(excel_file, sheet_name='Calibration Table_WN', header=0)
    
    # 채널 매핑 (컬럼명 → 채널명)
    channel_mapping = {
        'VIS 0.4': ('VI004', 'alb'),   # Albedo
        'VIS 0.5': ('VI005', 'alb'),
        'VIS 0.6': ('VI006', 'alb'),
        'VIS 0.8': ('VI008', 'alb'),
        'NIR 1.3': ('NR013', 'alb'),
        'NIR 1.6': ('NR016', 'alb'),
        'IR 3.8': ('SW038', 'bt'),     # Brightness Temperature
        'IR 6.3': ('WV063', 'bt'),
        'IR 6.9': ('WV069', 'bt'),
        'IR 7.3': ('WV073', 'bt'),
        'IR 8.7': ('IR087', 'bt'),
        'IR 9.6': ('IR096', 'bt'),
        'IR 10.5': ('IR105', 'bt'),
        'IR 11.2': ('IR112', 'bt'),
        'IR 12.3': ('IR123', 'bt'),
        'IR 13.3': ('IR133', 'bt'),
    }
    
    print(f"\n📊 채널별 Conversion Table 추출 중...")
    if lowercase:
        print("   ✅ 소문자 파일명 사용 (실제 NetCDF 파일명과 일치)")
    
    extracted_count = 0
    
    for excel_col, (channel_name, data_type) in channel_mapping.items():
        try:
            # 해당 채널 컬럼 찾기
            col_idx = None
            for idx, col in enumerate(df.columns):
                if excel_col in str(col):
                    col_idx = idx
                    break
            
            if col_idx is None:
                print(f"  ⚠️  {channel_name}: 컬럼을 찾을 수 없음")
                continue
            
            # Count 컬럼과 물리값 컬럼 찾기
            count_col = df.iloc[:, 0]
            
            # Albedo는 두 번째, BT는 세 번째 컬럼
            if data_type == 'alb':
                value_col_idx = col_idx + 1
            else:  # bt
                value_col_idx = col_idx + 2
            
            values = df.iloc[:, value_col_idx]
            
            # NaN 제거 및 숫자 추출
            valid_mask = ~values.isna()
            count_values = count_col[valid_mask]
            physical_values = values[valid_mask]
            
            # Count가 연속적인지 확인
            if len(count_values) > 0 and count_values.iloc[0] == 'Count':
                count_values = count_values.iloc[1:]
                physical_values = physical_values.iloc[1:]
            
            # 숫자로 변환
            try:
                count_values = pd.to_numeric(count_values, errors='coerce')
                physical_values = pd.to_numeric(physical_values, errors='coerce')
                
                valid_mask = ~(count_values.isna() | physical_values.isna())
                count_values = count_values[valid_mask]
                physical_values = physical_values[valid_mask]
                
            except Exception as e:
                print(f"  ⚠️  {channel_name}: 숫자 변환 실패 - {e}")
                continue
            
            if len(physical_values) == 0:
                print(f"  ⚠️  {channel_name}: 유효한 데이터 없음")
                continue
            
            # Count 순서대로 정렬
            sorted_idx = count_values.sort_values().index
            sorted_values = physical_values.loc[sorted_idx].values
            
            # 파일명 결정 (대소문자)
            suffix = 'con_alb' if data_type == 'alb' else 'con_bt'
            
            if lowercase:
                # 소문자로 저장 (실제 파일명과 일치)
                output_file = output_dir / f'{channel_name.lower()}_{suffix}.txt'
                display_name = channel_name.lower()
            else:
                # 대문자로 저장 (기존 방식)
                output_file = output_dir / f'{channel_name}_{suffix}.txt'
                display_name = channel_name
            
            np.savetxt(output_file, sorted_values, fmt='%.6f')
            
            print(f"  ✅ {display_name}: {len(sorted_values):,}개 값 → {output_file.name}")
            print(f"      범위: {sorted_values.min():.3f} ~ {sorted_values.max():.3f}")
            
            extracted_count += 1
            
        except Exception as e:
            print(f"  ❌ {channel_name}: 추출 실패 - {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n✅ 완료: {extracted_count}/{len(channel_mapping)}개 채널 추출")
    print(f"📁 출력 디렉토리: {output_dir.absolute()}")


def verify_conversion_tables(conv_table_dir: Path):
    """추출된 Conversion Table 검증"""
    print(f"\n🔍 Conversion Table 검증 중...")
    
    txt_files = sorted(conv_table_dir.glob('*.txt'))
    
    if not txt_files:
        print("  ⚠️  텍스트 파일을 찾을 수 없습니다.")
        return
    
    print(f"\n발견된 파일: {len(txt_files)}개")
    
    for txt_file in txt_files:
        try:
            data = np.loadtxt(txt_file)
            print(f"  {txt_file.name:25s}: {len(data):6,}개 값, "
                  f"범위 [{data.min():8.3f}, {data.max():8.3f}]")
        except Exception as e:
            print(f"  ❌ {txt_file.name}: {e}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='GK2A AMI Conversion Table 추출'
    )
    parser.add_argument('excel_file', type=Path,
                       help='GK2A Conversion Table Excel 파일')
    parser.add_argument('--output-dir', type=Path, 
                       default=Path('./conversion_table'),
                       help='출력 디렉토리 (기본값: ./conversion_table)')
    parser.add_argument('--verify', action='store_true',
                       help='추출 후 검증 수행')
    parser.add_argument('--uppercase', action='store_true',
                       help='대문자 파일명 사용 (기본값: 소문자)')
    
    args = parser.parse_args()
    
    # Excel 파일 존재 확인
    if not args.excel_file.exists():
        print(f"❌ 오류: {args.excel_file} 파일을 찾을 수 없습니다.")
        exit(1)
    
    # 추출 (기본적으로 소문자)
    extract_conversion_tables(
        args.excel_file, 
        args.output_dir,
        lowercase=not args.uppercase
    )
    
    # 검증
    if args.verify:
        verify_conversion_tables(args.output_dir)
    
    print("\n" + "="*70)
    print("💡 사용법:")
    print("="*70)
    print("""
# GK2A 데이터 읽을 때 이 디렉토리 지정
from gk2a_reader import GK2AReader

reader = GK2AReader(conversion_table_dir=Path('./conversion_table'))
data = reader.read_l1b_file('gk2a_ami_le1b_sw038_*.nc')
print(f"물리값 범위: {data['data'].min():.2f} ~ {data['data'].max():.2f}")

# 소문자 파일명으로 생성했으므로 자동으로 매칭됩니다:
# sw038_con_bt.txt, ir112_con_bt.txt 등
""")