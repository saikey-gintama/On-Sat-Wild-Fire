# ✅ 실제 Conversion Table 사용 가이드

## 🎉 이제 실제 GK2A Conversion Table을 사용할 수 있습니다!

Excel 파일에서 16개 채널의 Conversion Table을 성공적으로 추출했습니다.

## 📊 추출된 Conversion Table

### 가시광/근적외 채널 (Albedo)
| 채널 | 파일명 | 값 개수 | 범위 |
|------|--------|---------|------|
| VI004 (0.47μm) | `VI004_con_alb.txt` | 2,048 | -0.011 ~ 1.148 |
| VI005 (0.51μm) | `VI005_con_alb.txt` | 2,048 | -0.011 ~ 1.156 |
| VI006 (0.64μm) | `VI006_con_alb.txt` | 4,096 | -0.012 ~ 1.208 |
| VI008 (0.86μm) | `VI008_con_alb.txt` | 8,192 | -0.012 ~ 1.214 |
| NR013 (1.38μm) | `NR013_con_alb.txt` | 4,096 | -0.012 ~ 1.225 |
| NR016 (1.61μm) | `NR016_con_alb.txt` | 2,048 | -0.013 ~ 1.307 |

### 적외선 채널 (Brightness Temperature, K)
| 채널 | 파일명 | 값 개수 | 범위 |
|------|--------|---------|------|
| **SW038 (3.83μm)** | `SW038_con_bt.txt` | 16,345 | 152.8 ~ 400.0 |
| WV063 (6.24μm) | `WV063_con_bt.txt` | 4,057 | 135.0 ~ 330.1 |
| WV069 (6.95μm) | `WV069_con_bt.txt` | 8,153 | 120.0 ~ 330.0 |
| WV073 (7.34μm) | `WV073_con_bt.txt` | 8,153 | 110.1 ~ 330.0 |
| IR087 (8.59μm) | `IR087_con_bt.txt` | 8,153 | 110.0 ~ 330.0 |
| IR096 (9.63μm) | `IR096_con_bt.txt` | 8,153 | 100.0 ~ 330.0 |
| IR105 (10.4μm) | `IR105_con_bt.txt` | 8,153 | 100.0 ~ 330.1 |
| **IR112 (11.2μm)** | `IR112_con_bt.txt` | 8,154 | 81.9 ~ 330.1 |
| IR123 (12.4μm) | `IR123_con_bt.txt` | 8,155 | 86.6 ~ 330.1 |
| IR133 (13.3μm) | `IR133_con_bt.txt` | 8,157 | 75.4 ~ 330.1 |

## 🚀 사용 방법

먼저 `conversion_table/` 디렉토리에 채널별 변환 테이블을 생성합니다.

```bash
python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table
```

### 방법 1: 기존 코드 그대로 사용 (권장)

`conversion_table/` 디렉토리에 변환 테이블(*_con_bt.txt, *_con_alb.txt)이 존재한다면, 코드를 수정할 필요가 없습니다!

```bash
# 그냥 실행하면 됩니다
python fire_detection_optical_flow.py ./your_netcdf_files/

# 또는 예제 실행
python run_examples.py
```

`gk2a_reader.py`가 자동으로 `./conversion_table/` 디렉토리를 찾습니다.

### 방법 2: 다른 위치에 있을 때

```python
from pathlib import Path
from fire_detection_optical_flow import FireFlowVisualizer

# Conversion table 위치 지정
visualizer = FireFlowVisualizer(flow_method='farneback')

# GK2AReader는 자동으로 conversion_table_dir을 찾지만,
# 명시적으로 지정하려면:
from gk2a_reader import GK2AReader

reader = GK2AReader(
    conversion_table_dir=Path('/path/to/conversion_table')
)
```

### 방법 3: 직접 테이블 사용

```python
import numpy as np

# Conversion table 로드
sw038_bt = np.loadtxt('./conversion_table/SW038_con_bt.txt')
ir112_bt = np.loadtxt('./conversion_table/IR112_con_bt.txt')

# DN 값을 물리값으로 변환
dn_value = 5000  # 예시
physical_value = sw038_bt[dn_value]
print(f"DN {dn_value} → {physical_value:.2f} K")
```

## 🔬 검증 예제

실제 Conversion Table이 제대로 작동하는지 확인:

```python
from pathlib import Path
from gk2a_reader import GK2AReader
import numpy as np

# Reader 초기화
reader = GK2AReader(conversion_table_dir=Path('./conversion_table'))

# NetCDF 파일 읽기
data = reader.read_l1b_file(
    Path('gk2a_ami_le1b_sw038_fd020ge_202301010300.nc')
)

print(f"채널: {data['channel']}")
print(f"데이터 크기: {data['data'].shape}")
print(f"물리값 범위: {data['data'].min():.2f} ~ {data['data'].max():.2f} K")
print(f"평균 온도: {np.nanmean(data['data']):.2f} K")

# 기대값: 지표 온도는 대략 250-320K 범위
# 산불 지역은 350K 이상
```

## 📈 샘플 vs 실제 비교

### 이전 (샘플 테이블)
```
SW038: 200K ~ 400K (단순 선형)
IR112: 200K ~ 320K (단순 선형)
```

### 현재 (실제 테이블)
```
SW038: 152.8K ~ 400.0K (16,345개 정밀 값)
IR112: 81.9K ~ 330.1K (8,154개 정밀 값)
```

실제 테이블은:
- ✅ 더 넓은 온도 범위
- ✅ 더 정밀한 값 (6자리 소수점)
- ✅ 비선형 변환 정확히 반영
- ✅ GK2A 공식 Calibration 적용

## 🎯 산불탐지 성능 향상

실제 Conversion Table 사용 시 예상 개선:

1. **정확한 온도 측정**
   - 산불 온도 (350-400K) 정확도 ↑
   - BTD (온도차) 계산 정확도 ↑

2. **임계값 신뢰도 향상**
   - 절대온도 테스트: 320K/350K 기준 정확
   - Context Test: RMSD 계산 정밀도 ↑

3. **오탐지 감소**
   - 정확한 물리값으로 지표 온도 판별
   - 도심지/나대지 구분 개선

## 💡 추가 팁

### Excel 파일에서 직접 재추출하기

나중에 다른 버전의 Conversion Table을 사용하려면:

```bash
python 1_extract_conversion_table.py \
    path/to/gk-2a_ami_conversion_table_vX.X.xlsx \
    --output-dir ./conversion_table_new \
    --verify
```

### 채널별 특성 확인

```python
import numpy as np
import matplotlib.pyplot as plt

# SW038 Conversion Table 시각화
sw038_bt = np.loadtxt('./conversion_table/SW038_con_bt.txt')

plt.figure(figsize=(10, 6))
plt.plot(sw038_bt, linewidth=0.5)
plt.xlabel('DN (Digital Number)')
plt.ylabel('Brightness Temperature (K)')
plt.title('SW038 (Ch07) Conversion Table')
plt.grid(True, alpha=0.3)
plt.savefig('sw038_conversion_curve.png', dpi=150)
```

### 성능 벤치마크

```python
import time
import numpy as np

# 성능 테스트
conv_table = np.loadtxt('./conversion_table/SW038_con_bt.txt')
test_dn = np.random.randint(0, len(conv_table), size=(5500, 5500))

start = time.time()
result = conv_table[test_dn]
elapsed = time.time() - start

print(f"변환 시간: {elapsed:.3f}초")
print(f"데이터 크기: {test_dn.size:,}개 픽셀")
print(f"처리 속도: {test_dn.size/elapsed:,.0f} 픽셀/초")
```

## ✅ 체크리스트

실제 Conversion Table이 제대로 설정되었는지 확인:

- [x] `conversion_table/` 디렉토리 존재
- [x] 16개 `.txt` 파일 모두 존재
- [x] SW038, IR112 파일 확인 (산불탐지 핵심)
- [x] 파일 크기 확인 (SW038: ~176KB, IR112: ~88KB)
- [ ] 실제 NetCDF 파일로 테스트
- [ ] 온도 범위 확인 (250-320K 정상 범위)

## 🎓 참고

- **원본 파일**: `gk-2a_ami_conversion_table_v3.0.xlsx` (2019.04.15)
- **버전**: v3.0
- **출처**: 국가기상위성센터
- **추출 스크립트**: `1_extract_conversion_table.py`

---

**이제 완전한 GK2A 산불탐지 시스템을 갖추셨습니다!** 🔥🛰️

다음 단계:
1. 실제 NetCDF 파일로 테스트
2. 산불 사례로 검증
3. 필요시 DEM, Cloud Mask 추가





''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
'''''''''''''''' 출력 예시 ''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''

PS E:\VS python\Wild Fire> python .\1_extract_conversion_table.py "20190415_gk-2a ami conversion table_v3.0.xlsx" --output-dir ./conversion_table --verify
📖 Excel 파일 읽는 중: 20190415_gk-2a ami conversion table_v3.0.xlsx

📊 채널별 Conversion Table 추출 중...
   ✅ 소문자 파일명 사용 (실제 NetCDF 파일명과 일치)
  ✅ vi004: 2,048개 값 → vi004_con_alb.txt
      범위: -0.011 ~ 1.148
  ✅ vi005: 2,048개 값 → vi005_con_alb.txt
      범위: -0.011 ~ 1.156
  ✅ vi006: 4,096개 값 → vi006_con_alb.txt
      범위: -0.012 ~ 1.208
  ✅ vi008: 8,192개 값 → vi008_con_alb.txt
      범위: -0.012 ~ 1.214
  ✅ nr013: 4,096개 값 → nr013_con_alb.txt
      범위: -0.012 ~ 1.225
  ✅ nr016: 2,048개 값 → nr016_con_alb.txt
      범위: -0.013 ~ 1.307
  ✅ sw038: 16,345개 값 → sw038_con_bt.txt
      범위: 152.770 ~ 400.010
  ✅ wv063: 4,057개 값 → wv063_con_bt.txt
      범위: 134.988 ~ 330.063
  ✅ wv069: 8,153개 값 → wv069_con_bt.txt
      범위: 119.961 ~ 330.030
  ✅ wv073: 8,153개 값 → wv073_con_bt.txt
      범위: 110.053 ~ 330.036
  ✅ ir087: 8,153개 값 → ir087_con_bt.txt
      범위: 110.006 ~ 330.041
  ✅ ir096: 8,153개 값 → ir096_con_bt.txt
      범위: 99.978 ~ 330.043
  ✅ ir105: 8,153개 값 → ir105_con_bt.txt
      범위: 100.001 ~ 330.053
  ✅ ir112: 8,154개 값 → ir112_con_bt.txt
      범위: 81.853 ~ 330.052
  ✅ ir123: 8,155개 값 → ir123_con_bt.txt
      범위: 86.582 ~ 330.055
  ✅ ir133: 8,157개 값 → ir133_con_bt.txt
      범위: 75.393 ~ 330.060

✅ 완료: 16/16개 채널 추출
📁 출력 디렉토리: E:\VS python\Wild Fire\conversion_table

🔍 Conversion Table 검증 중...

발견된 파일: 16개
  ir087_con_bt.txt         :  8,153개 값, 범위 [ 110.006,  330.041]
  ir096_con_bt.txt         :  8,153개 값, 범위 [  99.978,  330.043]
  ir105_con_bt.txt         :  8,153개 값, 범위 [ 100.001,  330.053]
  ir112_con_bt.txt         :  8,154개 값, 범위 [  81.853,  330.052]
  ir123_con_bt.txt         :  8,155개 값, 범위 [  86.582,  330.055]
  ir133_con_bt.txt         :  8,157개 값, 범위 [  75.393,  330.060]
  nr013_con_alb.txt        :  4,096개 값, 범위 [  -0.012,    1.225]
  nr016_con_alb.txt        :  2,048개 값, 범위 [  -0.013,    1.307]
  sw038_con_bt.txt         : 16,345개 값, 범위 [ 152.770,  400.010]
  vi004_con_alb.txt        :  2,048개 값, 범위 [  -0.011,    1.148]
  vi005_con_alb.txt        :  2,048개 값, 범위 [  -0.011,    1.156]
  vi006_con_alb.txt        :  4,096개 값, 범위 [  -0.012,    1.208]
  vi008_con_alb.txt        :  8,192개 값, 범위 [  -0.012,    1.214]
  wv063_con_bt.txt         :  4,057개 값, 범위 [ 134.988,  330.063]
  wv069_con_bt.txt         :  8,153개 값, 범위 [ 119.961,  330.030]
  wv073_con_bt.txt         :  8,153개 값, 범위 [ 110.053,  330.036]

======================================================================
💡 사용법:
======================================================================

# GK2A 데이터 읽을 때 이 디렉토리 지정
from gk2a_reader import GK2AReader

reader = GK2AReader(conversion_table_dir=Path('./conversion_table'))
data = reader.read_l1b_file('gk2a_ami_le1b_sw038_*.nc')
print(f"물리값 범위: {data['data'].min():.2f} ~ {data['data'].max():.2f}")

# 소문자 파일명으로 생성했으므로 자동으로 매칭됩니다:
# sw038_con_bt.txt, ir112_con_bt.txt 등

PS E:\VS python\Wild Fire> 



========================== 20260211
PS E:\VS python\Wild Fire> python .\c1_extract_conversion_table.py '.\20190415_gk-2a ami conversion table_v3.0.xlsx' --output-dir ./conversion_table
📖 Excel 파일 읽는 중: 20190415_gk-2a ami conversion table_v3.0.xlsx

📊 채널별 Conversion Table 추출 중...
  ✅ vi004: 2,048개 값 → vi004_con_alb.txt
      범위: -0.011 ~ 1.148
  ✅ vi005: 2,048개 값 → vi005_con_alb.txt
      범위: -0.011 ~ 1.156
  ✅ vi006: 4,096개 값 → vi006_con_alb.txt
      범위: -0.012 ~ 1.208
  ✅ vi008: 8,192개 값 → vi008_con_alb.txt
      범위: -0.012 ~ 1.214
  ✅ nr013: 4,096개 값 → nr013_con_alb.txt
      범위: -0.012 ~ 1.225
  ✅ nr016: 2,048개 값 → nr016_con_alb.txt
      범위: -0.013 ~ 1.307
  ✅ sw038: 16,345개 값 → sw038_con_bt.txt
      범위: 152.770 ~ 400.010
  ✅ wv063: 4,057개 값 → wv063_con_bt.txt
      범위: 134.988 ~ 330.063
  ✅ wv069: 8,153개 값 → wv069_con_bt.txt
      범위: 119.961 ~ 330.030
  ✅ wv073: 8,153개 값 → wv073_con_bt.txt
      범위: 110.053 ~ 330.036
  ✅ ir087: 8,153개 값 → ir087_con_bt.txt
      범위: 110.006 ~ 330.041
  ✅ ir096: 8,153개 값 → ir096_con_bt.txt
      범위: 99.978 ~ 330.043
  ✅ ir105: 8,153개 값 → ir105_con_bt.txt
      범위: 100.001 ~ 330.053
  ✅ ir112: 8,154개 값 → ir112_con_bt.txt
      범위: 81.853 ~ 330.052
  ✅ ir123: 8,155개 값 → ir123_con_bt.txt
      범위: 86.582 ~ 330.055
  ✅ ir133: 8,157개 값 → ir133_con_bt.txt
      범위: 75.393 ~ 330.060

✅ 완료: 16/16개 채널 추출
📁 출력 디렉토리: E:\VS python\Wild Fire\conversion_table