# 천리안위성 2A호 산불탐지 및 Optical Flow 시각화

GK2A AMI Level 1B 자료를 이용한 산불(Forest Fire) 탐지 알고리즘 구현 및 화재 픽셀의 이동 패턴을 Optical Flow로 시각화하는 도구입니다.

## 📋 목차
- [기능](#기능)
- [필요 데이터](#필요-데이터)
- [설치](#설치)
- [사용법](#사용법)
- [알고리즘 상세](#알고리즘-상세)
- [출력 예시](#출력-예시)

## ✨ 기능

### 1. 산불탐지 알고리즘 (ATBD v1.1 기반)
- ✅ 절대온도 테스트 (Absolute Fire Test)
- ✅ 산불후보화소 선정 (Potential Fire Identification)
- ✅ 주변영역 대비 상대온도 비교 (Context Test)
- ✅ BTD (Brightness Temperature Difference) 활용
- ✅ 주야간 구분 (SZA 기반)
- ⚠️ 고도영향 저감 (DEM 필요, 현재 미구현)
- ⚠️ 오탐지 제거 (구름/도심지/해안가, 부분 구현)

### 2. Optical Flow 계산
화재 픽셀의 시간에 따른 이동 패턴을 분석합니다.

지원하는 알고리즘:
- **Lucas-Kanade** (sparse) - 화재 픽셀만 추적
- **Farneback** (dense) - 전체 영역 flow 계산 (기본값)
- **TV-L1** (dense) - 고정밀 dense flow
- **DIS** (dense) - 빠른 dense flow
- **DeepFlow** (dense) - 고품질 (opencv-contrib 필요)

### 3. 4분할 시각화
- Ch07 (SW038, 3.83μm): 단파적외선
- Ch14 (IR112, 11.2μm): 열적외선
- BTD (SW038 - IR112): 채널온도차
- Optical Flow: 화재 픽셀 이동 패턴

## 📦 필요 데이터

### 기본 채널 (현재 구현)
| 채널 | 파장 | 해상도 | 용도 |
|------|------|--------|------|
| **Ch07 (SW038)** | 3.83μm | 2km | 산불탐지 (고온 감지) |
| **Ch14 (IR112)** | 11.2μm | 2km | 산불탐지 (배경온도) |
| Ch03 (VI006) | 0.64μm | 0.5km | 오탐지 제거 (선택) |

### 추가 권장 채널 (완벽한 구현용)
| 채널 | 파장 | 해상도 | 용도 |
|------|------|--------|------|
| **Ch04 (VI008)** | 0.86μm | 1km | NDVI/NBR 계산 |
| Ch05 (NR013) | 1.38μm | 2km | NBR 계산 |

### 보조 자료
- **구름 마스크** (Cloud Mask) - L2 산출물
- **DEM** (Digital Elevation Model) - 고도영향 저감용
- **태양천정각** (SZA) - 주야간 구분용
- **Conversion Table** - DN → 물리값 변환

## 🔧 설치

### 1. 필수 패키지
```bash
pip install numpy netCDF4 matplotlib opencv-python scipy
```

### 2. Optical Flow 고급 기능 (선택)
```bash
# TV-L1, DIS 지원
pip install opencv-contrib-python

# 또는 기존 opencv와 충돌시
pip uninstall opencv-python
pip install opencv-contrib-python
```

### 3. Conversion Table 준비

이 프로젝트는 **conversion_table/ 디렉토리에 DN→물리값 변환 테이블(*_con_bt.txt, *_con_alb.txt)이 이미 존재**한다는 가정 하에 동작합니다.

#### 변환 테이블 생성 (권장)
국가기상위성센터에서 제공하는 **GK2A AMI DN 변환표(엑셀)**로부터 추출해 생성합니다.

```bash
python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table
```

생성 결과 예시:
```
conversion_table/
├── SW038_con_bt.txt
├── IR112_con_bt.txt
├── VI006_con_alb.txt
└── ...
```

## 🚀 사용법

### 방법 1: 커맨드라인 (간단)

```bash
# 기본 사용 (Farneback flow)
python fire_detection_optical_flow.py /path/to/netcdf/files

# Optical Flow 방법 선택
python fire_detection_optical_flow.py /path/to/netcdf/files \
    --flow-method lucas-kanade

# 시간 간격 조정 (4분 전과 비교)
python fire_detection_optical_flow.py /path/to/netcdf/files \
    --time-delta 4

# 출력 디렉토리 지정
python fire_detection_optical_flow.py /path/to/netcdf/files \
    --output-dir ./results \
    --flow-method tvl1
```

### 방법 2: Python 스크립트

```python
from pathlib import Path
from fire_detection_optical_flow import FireFlowVisualizer

# 초기화
visualizer = FireFlowVisualizer(flow_method='farneback')

# NetCDF 파일 리스트
nc_files = sorted(Path('/data/gk2a').glob('*.nc'))

# 처리 및 시각화
visualizer.process_and_visualize(
    nc_files=nc_files,
    time_delta_minutes=2,
    output_dir=Path('./output')
)
```

### 방법 3: 고급 사용 (채널 통합)

```python
from pathlib import Path
from gk2a_reader import batch_read_channels
from fire_detection_optical_flow import FireDetector, OpticalFlowCalculator
import matplotlib.pyplot as plt

# 1. 다중 채널 읽기
files = {
    'SW038': Path('gk2a_ami_le1b_sw038_fd020ge_202301010300.nc'),
    'IR112': Path('gk2a_ami_le1b_ir112_fd020ge_202301010300.nc'),
    'VI006': Path('gk2a_ami_le1b_vi006_fd005ge_202301010300.nc')
}

data = batch_read_channels(files, 
                           conversion_table_dir=Path('./conversion_table'))

# 2. 산불 탐지
detector = FireDetector()
fire_result = detector.detect_fire(
    swir_bt=data['sw038'],
    tir_bt=data['ir112'],
    vis_ref=data.get('vi006')
)

# 3. 결과 확인
print(f"탐지된 화재 픽셀: {fire_result['fire_mask'].sum()}개")
print(f"절대산불: {fire_result['abs_fire'].sum()}개")
print(f"산불후보: {fire_result['pot_fire'].sum()}개")

# 4. Optical Flow 계산 (이전 프레임 필요)
flow_calc = OpticalFlowCalculator(method='lucas-kanade')
flow_result = flow_calc.calculate_flow(
    prev_frame=prev_swir,
    curr_frame=data['sw038'],
    fire_mask=fire_result['fire_mask']
)
```

## 📊 알고리즘 상세

### 산불탐지 흐름

```
입력: SW038, IR112 밝기온도
  ↓
[1] 전처리
  ├─ DQF 처리 (에러 픽셀 제거)
  ├─ Bit masking (채널별)
  ├─ 물리값 변환 (DN → BT)
  └─ 온도 기본도 생성 (median filter 7×7)
  ↓
[2] 절대산불 테스트
  ├─ 주간: T_SWIR > 350K
  └─ 야간: T_SWIR > 320K
  ↓
[3] 산불후보 선정
  ├─ (T_SWIR - T_SWIR_base) > 2K
  ├─ (BTD - BTD_base) > 2K
  └─ [주간만] ρ_NIR < 0.35
  ↓
[4] Context Test (주변영역 비교)
  ├─ (T_SWIR - T̄_SWIR) / RMSD > α
  ├─ (BTD - B̄TD) / RMSD > β
  ├─ (T_SWIR - T̄_SWIR) > γ
  └─ (BTD - B̄TD) > τ
  ↓
[5] 최종 산불 마스크
  = 절대산불 ∪ (산불후보 ∩ Context통과)
```

### 임계값 (ATBD Table 2.6)

| 테스트 | 주간 | 야간 |
|--------|------|------|
| 절대산불 (K) | 350 | 320 |
| α | 2.5 | 2.0 |
| β | 6.3 | 4.0 |
| γ (K) | 4.0 | 2.0 |
| τ (K) | 2.5 | 2.0 |

### Optical Flow 방법별 특징

| 방법 | 타입 | 속도 | 정확도 | 특징 |
|------|------|------|--------|------|
| **Lucas-Kanade** | Sparse | 빠름 | 중간 | 화재 픽셀만 추적, 메모리 효율적 |
| **Farneback** | Dense | 중간 | 좋음 | 균형잡힌 성능, 기본값 |
| **TV-L1** | Dense | 느림 | 매우 좋음 | 고정밀, 노이즈 강건 |
| **DIS** | Dense | 빠름 | 좋음 | 빠른 dense flow |
| **DeepFlow** | Dense | 느림 | 최고 | 최고 품질, contrib 필요 |

## 📈 출력 예시

### 4분할 시각화
```
┌─────────────────┬─────────────────┐
│  Ch07 (SW038)   │  Ch14 (IR112)   │
│  단파적외선       │  열적외선        │
│  250-350K       │  250-320K       │
└─────────────────┴─────────────────┘
┌─────────────────┬─────────────────┐
│  BTD            │  Optical Flow   │
│  (SW038-IR112)  │  화재픽셀 이동   │
│  -10~30K        │  HSV/화살표      │
└─────────────────┴─────────────────┘
```

### 출력 파일
```
output/
├── fire_flow_gk2a_ami_le1b_sw038_fd020ge_202301010300.png
├── fire_flow_gk2a_ami_le1b_sw038_fd020ge_202301010302.png
├── fire_flow_gk2a_ami_le1b_sw038_fd020ge_202301010304.png
└── ...
```

## ⚠️ 현재 제한사항

1. **고도영향 저감 미구현**: DEM 데이터 필요
2. **구름 마스크 간소화**: L2 산출물 대신 임시 마스크 사용
3. **오탐지 제거 부분 구현**: NDVI/NBR 기반 제거 로직 선택적
4. **Conversion Table**: 샘플은 선형 근사, 실제 테이블 권장

## 🔍 검증 및 성능

ATBD v1.1 기준 (Himawari-8 AHI 모의자료):
- **정탐지율 (POD)**: 87.17%
- **오탐지율 (FAR)**: 15.20%
- 야간 성능 > 주간 성능

2023년 실제 산불 검증:
- 100ha 이상 대형 산불 탐지율: ~72%
- 평균 탐지 지연: 20-30분

## 📚 참고문헌

1. 국가기상위성센터 (2024). "GK2A AMI FF(Forest Fire) ATBD v1.1"
2. 국가기상위성센터 (2019). "천리안위성 2A호 Level 1B 자료 사용자 매뉴얼"
3. Giglio et al. (2003). "An Enhanced Contextual Fire Detection Algorithm for MODIS"
4. Schroeder et al. (2014). "The New VIIRS 375m Active Fire Detection Data Product"

## 💡 팁

### 처리 속도 향상
```python
# Sparse flow로 화재 픽셀만 추적 (10배 빠름)
visualizer = FireFlowVisualizer(flow_method='lucas-kanade')

# DIS로 빠른 dense flow (Farneback의 2배 빠름)
visualizer = FireFlowVisualizer(flow_method='dis')
```

### 정확도 향상
```python
# TV-L1로 고정밀 flow (느리지만 정확)
visualizer = FireFlowVisualizer(flow_method='tvl1')

# 시간 간격 늘려 큰 움직임 포착
visualizer.process_and_visualize(nc_files, time_delta_minutes=10)
```

### 메모리 절약
```python
# 영역 크기 축소 (ELA 대신 LA 사용)
# Lucas-Kanade sparse flow 사용
# 결과를 즉시 저장하고 메모리 해제
```

## 🤝 기여

버그 리포트, 기능 제안, 코드 개선은 환영합니다!

## 📄 라이선스

이 코드는 교육 및 연구 목적으로 제공됩니다.
천리안위성 2A호 공식 알고리즘은 국가기상위성센터의 저작권을 따릅니다.