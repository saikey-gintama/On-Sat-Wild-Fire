#!/usr/bin/env python3
"""
천리안위성 2A호 산불탐지 실행 예제
"""

from pathlib import Path
import numpy as np
from fire_detection_optical_flow import FireDetector, OpticalFlowCalculator, FireFlowVisualizer
from gk2a_reader import GK2AReader, batch_read_channels


def example_1_simple_detection():
    """예제 1: 간단한 산불탐지"""
    print("\n" + "="*70)
    print("예제 1: 간단한 산불탐지")
    print("="*70)
    
    # 샘플 데이터 생성 (실제로는 NetCDF 파일 읽기)
    print("\n1. 샘플 데이터 생성...")
    h, w = 1000, 1000
    
    # 배경 온도
    swir_bt = np.random.normal(285, 5, (h, w))  # 평균 285K
    tir_bt = np.random.normal(280, 3, (h, w))   # 평균 280K
    
    # 산불 영역 추가 (5개 지점)
    fire_locations = [
        (300, 300), (500, 500), (700, 200),
        (200, 800), (800, 700)
    ]
    
    for y, x in fire_locations:
        # 고온 영역 생성 (10x10 픽셀)
        y_slice = slice(max(0, y-5), min(h, y+5))
        x_slice = slice(max(0, x-5), min(w, x+5))
        
        swir_bt[y_slice, x_slice] += np.random.uniform(30, 60)
        tir_bt[y_slice, x_slice] += np.random.uniform(5, 15)
    
    print(f"   배경 온도 - SWIR: {swir_bt.mean():.1f}K, TIR: {tir_bt.mean():.1f}K")
    print(f"   산불 지점: {len(fire_locations)}개")
    
    # 2. 산불 탐지
    print("\n2. 산불 탐지 수행...")
    detector = FireDetector()
    result = detector.detect_fire(
        swir_bt=swir_bt,
        tir_bt=tir_bt
    )
    
    # 3. 결과 출력
    print("\n3. 탐지 결과:")
    print(f"   절대산불: {result['abs_fire'].sum():,}개 픽셀")
    print(f"   산불후보: {result['pot_fire'].sum():,}개 픽셀")
    print(f"   최종산불: {result['fire_mask'].sum():,}개 픽셀")
    print(f"   BTD 범위: {result['btd'].min():.1f} ~ {result['btd'].max():.1f} K")
    
    # 4. 간단한 시각화
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].imshow(swir_bt, cmap='hot', vmin=250, vmax=350)
        axes[0, 0].set_title('SWIR Brightness Temperature')
        axes[0, 0].colorbar = plt.colorbar(axes[0, 0].images[0], ax=axes[0, 0])
        
        axes[0, 1].imshow(tir_bt, cmap='coolwarm', vmin=250, vmax=320)
        axes[0, 1].set_title('TIR Brightness Temperature')
        
        axes[1, 0].imshow(result['btd'], cmap='RdYlBu_r', vmin=-10, vmax=30)
        axes[1, 0].set_title('BTD (SWIR - TIR)')
        
        axes[1, 1].imshow(swir_bt, cmap='gray', alpha=0.5)
        fire_y, fire_x = np.where(result['fire_mask'])
        axes[1, 1].scatter(fire_x, fire_y, c='red', s=5, marker='x')
        axes[1, 1].set_title(f'Fire Detection ({result["fire_mask"].sum()} pixels)')
        
        plt.tight_layout()
        plt.savefig('./example_1_detection.png', dpi=150, bbox_inches='tight')
        print(f"\n시각화 저장: example_1_detection.png")
        plt.close()
    except Exception as e:
        print(f"시각화 오류: {e}")


def example_2_optical_flow():
    """예제 2: Optical Flow 계산"""
    print("\n" + "="*70)
    print("예제 2: Optical Flow 계산")
    print("="*70)
    
    # 샘플 데이터 생성
    print("\n1. 이동하는 화재 영역 생성...")
    h, w = 500, 500
    
    # 이전 프레임
    prev_swir = np.random.normal(285, 5, (h, w))
    fire_y, fire_x = 250, 200
    prev_swir[fire_y-10:fire_y+10, fire_x-10:fire_x+10] += 50
    
    # 현재 프레임 (화재가 오른쪽으로 이동)
    curr_swir = np.random.normal(285, 5, (h, w))
    new_fire_x = fire_x + 20
    curr_swir[fire_y-10:fire_y+10, new_fire_x-10:new_fire_x+10] += 50
    
    print(f"   화재 이동: ({fire_x}, {fire_y}) → ({new_fire_x}, {fire_y})")
    print(f"   예상 flow: (20, 0) 픽셀")
    
    # 2. 화재 마스크 생성
    fire_mask = np.zeros((h, w), dtype=bool)
    fire_mask[fire_y-10:fire_y+10, fire_x-10:fire_x+10] = True
    
    # 3. 여러 방법으로 Optical Flow 계산
    methods = ['lucas-kanade', 'farneback', 'dis']
    
    for method in methods:
        print(f"\n2. {method.upper()} Optical Flow 계산...")
        
        try:
            flow_calc = OpticalFlowCalculator(method=method)
            result = flow_calc.calculate_flow(
                prev_frame=prev_swir,
                curr_frame=curr_swir,
                fire_mask=fire_mask
            )
            
            if result['flow'] is not None:
                if result['method'] == 'sparse':
                    # Sparse flow
                    flow_vectors = result['flow']
                    avg_flow = flow_vectors.mean(axis=0)
                    print(f"   평균 flow: ({avg_flow[0]:.1f}, {avg_flow[1]:.1f}) 픽셀")
                    print(f"   추적 점: {len(flow_vectors)}개")
                    avg_speed = result['magnitude'].mean()
                else:
                    # Dense flow - flow는 (H, W, 2) shape
                    flow = result['flow']
                    # 화재 영역의 평균 flow - (N, 2) shape의 2D 배열
                    fire_flow = flow[fire_mask]
                    avg_flow_x = fire_flow[:, 0].mean()
                    avg_flow_y = fire_flow[:, 1].mean()
                    print(f"   화재영역 평균 flow: ({avg_flow_x:.1f}, {avg_flow_y:.1f}) 픽셀")

                    # magnitude도 fire_mask로 필터링
                    avg_speed = result['magnitude'][fire_mask].mean()
                    
                print(f"   평균 속도: {avg_speed:.2f} 픽셀/프레임")
            else:
                print(f"   Flow 계산 실패")
                
        except Exception as e:
            print(f"   오류: {e}")


def example_3_batch_processing():
    """예제 3: 배치 처리"""
    print("\n" + "="*70)
    print("예제 3: 배치 처리 (NetCDF 파일)")
    print("="*70)
    
    # 1. Conversion table 확인
    print("\n1. Conversion Table 확인...")
    ct_dir = Path('./conversion_table')

    required = [
        ct_dir / 'SW038_con_bt.txt',
        ct_dir / 'IR112_con_bt.txt',
        ct_dir / 'VI006_con_alb.txt',
    ]
    missing = [f for f in required if not f.exists()]
    if missing:
        print("   [ERROR] conversion_table이 없습니다. 먼저 아래 파일을 생성하세요:")
        for f in missing:
            print(f"     - {f}")
        print("\n   생성 방법:")
        print("     python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table")
        return

    print(f"   OK: {len(list(ct_dir.glob('*.txt')))}개 파일")

    # 2. NetCDF 파일 찾기
    print("\n2. NetCDF 파일 검색...")
    data_dir = Path('./files')  # 실제 데이터 경로로 변경
    
    if not data_dir.exists():
        print(f"   경고: {data_dir} 디렉토리가 없습니다.")
        print("   실제 데이터로 테스트하려면:")
        print("     mkdir -p ./files")
        print("     # GK2A NetCDF 파일을 ./files 에 복사")
        print("\n   [시뮬레이션 모드]")
        return
    
    nc_files = sorted(data_dir.glob('*.nc'))
    
    if not nc_files:
        print(f"   {data_dir}에 NetCDF 파일이 없습니다.")
        return
    
    print(f"   발견: {len(nc_files)}개 파일")
    
    # 3. 처리
    print("\n3. 배치 처리 시작...")
    
    try:
        visualizer = FireFlowVisualizer(flow_method='farneback')
        visualizer.process_and_visualize(
            nc_files=nc_files[:10],  # 처음 10개만
            time_delta_minutes=2,
            output_dir=Path('./output')
        )
        
        print("\n완료! 결과는 ./output 디렉토리에 저장되었습니다.")
        
    except Exception as e:
        print(f"   오류: {e}")
        import traceback
        traceback.print_exc()


def example_4_multi_channel():
    """예제 4: 다중 채널 통합"""
    print("\n" + "="*70)
    print("예제 4: 다중 채널 통합")
    print("="*70)
    
    # 실제 파일 경로 (예시)
    files = {
        'SW038': Path('./files/gk2aamile1bsw038ko020lc202503221440.nc'),
        'IR112': Path('./files/gk2aamile1bir112ko020lc202503221440.nc'),
        'VI006': Path('./files/gk2aamile1bvi006ko005lc202503221440.nc')
    }
    
    # 파일 존재 확인
    existing_files = {k: v for k, v in files.items() if v.exists()}
    
    if not existing_files:
        print("   NetCDF 파일이 없습니다. 시뮬레이션 데이터를 사용합니다...")
        
        # 시뮬레이션 데이터
        h, w = 500, 500
        data = {
            'sw038': np.random.normal(285, 5, (h, w)),
            'ir112': np.random.normal(280, 3, (h, w)),
            'vi006': np.random.uniform(0.1, 0.5, (h, w)),
            'btd': None
        }
        
        # 산불 추가
        fire_y, fire_x = 250, 250
        data['sw038'][fire_y-10:fire_y+10, fire_x-10:fire_x+10] += 50
        data['ir112'][fire_y-10:fire_y+10, fire_x-10:fire_x+10] += 10
        data['vi006'][fire_y-10:fire_y+10, fire_x-10:fire_x+10] *= 0.5
        
        data['btd'] = data['sw038'] - data['ir112']
        
    else:
        print(f"\n발견된 파일: {len(existing_files)}개")
        
        try:
            data = batch_read_channels(
                existing_files,
                conversion_table_dir=Path('./conversion_table')
            )
        except Exception as e:
            print(f"   파일 읽기 오류: {e}")
            return
    
    # 산불 탐지
    print("\n산불 탐지 수행...")
    detector = FireDetector()
    result = detector.detect_fire(
        swir_bt=data['sw038'],
        tir_bt=data['ir112'],
        vis_ref=data.get('vi006')
    )
    
    print(f"\n결과:")
    print(f"  최종 산불: {result['fire_mask'].sum():,}개 픽셀")
    print(f"  BTD 범위: {result['btd'].min():.2f} ~ {result['btd'].max():.2f} K")


def main():
    """모든 예제 실행"""
    print("\n" + "="*70)
    print("천리안위성 2A호 산불탐지 및 Optical Flow - 실행 예제")
    print("="*70)
    
    examples = [
        ("간단한 산불탐지", example_1_simple_detection),
        ("Optical Flow 계산", example_2_optical_flow),
        ("배치 처리", example_3_batch_processing),
        ("다중 채널 통합", example_4_multi_channel),
    ]
    
    print("\n실행할 예제를 선택하세요:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    print(f"  {len(examples)+1}. 모두 실행")
    print("  0. 종료")
    
    try:
        choice = input("\n선택 (0-5): ").strip()
        
        if choice == '0':
            print("종료합니다.")
            return
        elif choice == str(len(examples) + 1):
            # 모두 실행
            for name, func in examples:
                try:
                    func()
                except Exception as e:
                    print(f"\n오류 발생 ({name}): {e}")
                    import traceback
                    traceback.print_exc()
        elif choice.isdigit() and 1 <= int(choice) <= len(examples):
            # 선택한 예제 실행
            idx = int(choice) - 1
            name, func = examples[idx]
            func()
        else:
            print("잘못된 선택입니다.")
            
    except KeyboardInterrupt:
        print("\n\n사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n오류: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()





'''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
'''''''''''''''' 출력 예시 ''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''

======================================================================
예제 1: 간단한 산불탐지
======================================================================

1. 샘플 데이터 생성...
   배경 온도 - SWIR: 285.0K, TIR: 280.0K
   산불 지점: 5개

2. 산불 탐지 수행...

3. 탐지 결과:
   절대산불: 5개 픽셀
   산불후보: 266,416개 픽셀
   최종산불: 5개 픽셀
   BTD 범위: -22.8 ~ 65.7 K

시각화 저장: example_1_detection.png



'''
