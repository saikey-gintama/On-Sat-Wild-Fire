# 천리안위성 2A호 산불탐지 및 Optical Flow 프로젝트

## 📦 제공된 파일

### 핵심 스크립트
1. **fire_detection_optical_flow.py** (27 KB)
   - `FireDetector`: 산불탐지 알고리즘 클래스
   - `OpticalFlowCalculator`: Optical Flow 계산 클래스  
   - `FireFlowVisualizer`: 통합 시각화 클래스
   - CLI 실행 지원

2. **gk2a_reader.py** (12 KB)
   - `GK2AReader`: NetCDF Level 1B 파일 읽기
   - DQF 처리, Bit masking, 물리값 변환
   - Conversion table 추출 스크립트

3. **run_examples.py** (11 KB)
   - 4가지 실행 예제
   - 대화형 메뉴
   - 시뮬레이션 데이터 생성

### 문서
4. **README.md** (10 KB)
   - 전체 프로젝트 설명
   - 알고리즘 상세 설명
   - 사용법 및 API 문서

5. **QUICKSTART.md** (3 KB)
   - 5분 빠른 시작 가이드
   - 문제 해결
   - 빠른 팁

6. **requirements.txt**
   - 필수 패키지 목록

## ✅ 구현된 기능

### 산불탐지 알고리즘 (ATBD v1.1 기반)
- ✅ **절대온도 테스트** - 주야간 구분 (350K/320K)
- ✅ **산불후보화소 선정** - BTD 및 기본도 비교
- ✅ **Context Test** - 주변영역 7×7~15×15 비교
- ✅ **DQF 처리** - Error 픽셀 제거
- ✅ **Bit masking** - 채널별 11/12/13/14 bits
- ✅ **물리값 변환** - DN → BT/Albedo (Conversion table)

### Optical Flow (5가지 방법)
- ✅ **Lucas-Kanade** (sparse) - 화재 픽셀만 추적
- ✅ **Farneback** (dense) - 균형잡힌 성능
- ✅ **TV-L1** (dense) - 고정밀
- ✅ **DIS** (dense) - 빠른 처리
- ✅ **DeepFlow** (dense) - 최고 품질

### 시각화
- ✅ **4분할 레이아웃** - SW038, IR112, BTD, Flow
- ✅ **HSV flow 표현** - 방향(색상) + 크기(명도)
- ✅ **화살표 오버레이** - 화재 픽셀 이동 벡터
- ✅ **자동 배치 처리** - 시계열 연속 처리

## ⚠️ 추가 구현 필요사항

### 1. 고도영향 저감 (Priority: HIGH)
**현재 상태**: 미구현 (코드 골격만 존재)

**필요한 것**:
```python
# DEM 데이터
dem = read_dem_file()  # SRTM 또는 ASTER GDEM

# 온도감률 추정
lapse_rate_swir, lapse_rate_tir = estimate_lapse_rate(
    reference_points=771,  # ATBD 2.4.3 참조
    distance_range=(200, 400)  # km
)

# 고도영향 저감 적용
swir_corrected = swir_bt - lapse_rate_swir * (dem - 100)
tir_corrected = tir_bt - lapse_rate_tir * (dem - 100)
```

**참고**: ATBD 2.4.3, 그림 2.12-2.15

### 2. 구름 마스크 통합 (Priority: HIGH)
**현재 상태**: 임시 마스크 사용

**필요한 것**:
```python
# L2 Cloud Mask 산출물 읽기
cloud_mask = read_l2_cloud_mask('gk2a_ami_le2_cld_*.nc')

# 'clear' 영역만 사용
valid_mask = (cloud_mask == 'clear')
```

**참고**: ATBD 2.3.2

### 3. NDVI/NBR 기반 오탐지 제거 (Priority: MEDIUM)
**현재 상태**: 코드 존재하나 비활성화

**필요한 것**:
```python
# Ch04 (0.86μm) 근적외선 필요
nir_ref = read_channel('VI008')

# NDVI 계산
ndvi = (nir_ref - vis_ref) / (nir_ref + vis_ref)

# NBR 계산 (Ch05 필요)
swir13_ref = read_channel('NR013')  # 1.38μm
nbr = (nir_ref - swir13_ref) / (nir_ref + swir13_ref)

# 오탐지 제거 (ATBD Equation 16-19)
urban_baresoil_test(ndvi, nbr, thresholds)
```

**참고**: ATBD 2.4.6, 수식 (16)-(19)

### 4. 실제 Conversion Table (Priority: HIGH)
**현재 상태**: 공식 엑셀 기반 추출(가능)

**필요한 것**:
- GK2A 공식 Conversion Table 다운로드
- 채널별 정확한 Calibration Coefficients 적용

**참고**: 
- ATBD 붙임4, Table 2.14
- Level 1B 매뉴얼 Section IV

### 5. 산업열 지역 마스킹 (Priority: LOW)
**현재 상태**: 미구현

**필요한 것**:
```python
# 상습 오탐지 지역 좌표 (ATBD Table 2.7)
industrial_areas = {
    'pohang_steel': [(lat, lon), ...],
    'gwangyang_steel': [...],
    # ... 총 10개 지역
}

# 산업열 플래그 (주황색 표시)
fire_type = classify_fire_or_industrial(fire_mask, industrial_areas)
```

**참고**: ATBD 2.6, 그림 2.25-2.26

### 6. 안정성 테스트 (Priority: MEDIUM)
**현재 상태**: 미구현

**필요한 것**:
```python
# 이전 시각(2분 전) 산출물과 비교
prev_fire_mask = load_previous_output(current_time - 2min)

# 연속성 확인
stable_fire = check_continuity(
    current_fire=fire_mask,
    previous_fire=prev_fire_mask,
    window=3x3
)
```

**참고**: ATBD 2.7

## 🔍 완벽한 구현을 위한 추가 데이터

### 필수 채널
| 채널 | 파장 | 용도 | 현재 상태 |
|------|------|------|----------|
| Ch07 (SW038) | 3.83μm | 산불탐지 | ✅ 있음 |
| Ch14 (IR112) | 11.2μm | 산불탐지 | ✅ 있음 |
| Ch03 (VI006) | 0.64μm | 오탐지 제거 | ✅ 있음 |
| **Ch04 (VI008)** | **0.86μm** | **NDVI** | ❌ **필요** |
| **Ch05 (NR013)** | **1.38μm** | **NBR** | ❌ **필요** |

### 보조 자료
| 자료 | 용도 | 현재 상태 |
|------|------|----------|
| **Cloud Mask (L2)** | 구름 제거 | ❌ **필요** |
| **DEM** | 고도영향 저감 | ❌ **필요** |
| **Solar Zenith Angle** | 주야간 구분 | ⚠️ 메타데이터 |
| **Conversion Table** | 물리값 변환 | ✅ 공식 테이블 사용 |
| Latitude/Longitude | 위치 정보 | ⚠️ 간소화 |
| Land/Sea Mask | 육지 필터링 | ⚠️ 미사용 |

## 📊 현재 성능 예상

### 예상 정확도 (DEM/구름마스크 없이)
- 정탐지율 (POD): ~70-80% (ATBD 87.17% 대비)
- 오탐지율 (FAR): ~20-30% (ATBD 15.20% 대비)

### 제한사항
1. **산악지역 성능 저하**: DEM 없어 고도영향 미보정
2. **구름 주변 오탐지**: 구름마스크 미적용
3. **주간 도심지 오탐지**: NDVI/NBR 미사용
4. **물리값 부정확**: 공식 Conversion Table

## 🎯 권장 개선 순서

### Phase 1: 기본 성능 확보 (1-2주)
1. ✅ ~~핵심 알고리즘 구현~~ (완료)
2. 📥 **실제 Conversion Table 적용**
3. 📥 **Ch04, Ch05 채널 추가**
4. 📥 **Cloud Mask L2 통합**

### Phase 2: 정확도 향상 (2-3주)
5. 🏔️ **DEM 데이터 통합**
6. 🌿 **NDVI/NBR 오탐지 제거**
7. 🏭 **산업열 지역 마스킹**

### Phase 3: 운영 최적화 (1-2주)
8. ⏱️ **안정성 테스트 (2분 연속성)**
9. 🚀 **배치 처리 최적화**
10. 📊 **정량 검증 도구**

## 💻 코드 사용 예제

### 현재 버전으로 실행
```bash
# 1. 환경 설정
pip install -r requirements.txt
python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table  # Conversion table 생성

# 2. 실행 (샘플 데이터)
python run_examples.py
# → "1. 간단한 산불탐지" 선택

# 3. 실제 데이터 (3채널만)
python fire_detection_optical_flow.py ./data \
    --flow-method farneback \
    --output-dir ./results
```

### 완벽한 버전 (미래)
```bash
# 모든 채널 + 보조자료
python fire_detection_optical_flow.py ./data \
    --channels sw038,ir112,vi006,vi008,nr013 \
    --cloud-mask ./cloud_mask \
    --dem ./dem.tif \
    --industrial-mask ./industrial_areas.json \
    --flow-method tvl1 \
    --enable-topo-correction \
    --enable-ndvi-rejection
```

## 📚 참고 자료

### 제공된 문서
1. **GK2A L1B 사용자 매뉴얼** (천리안위성_2A호_Level_1B_자료_사용시_참고할_수_있는_매뉴얼)
   - NetCDF 구조, DQF, Bit masking
   - Conversion table 사용법
   - GEOS projection

2. **FF ATBD v1.1** (외GK2A_L2_ATBD_국문_산불탐지_FF)
   - 알고리즘 상세 설명
   - 임계값 및 검증 결과
   - 고도영향 저감 방법

### 추가 필요 문서
- GK2A L2 Cloud Mask ATBD
- GK2A Calibration 문서
- DEM 데이터 사용 가이드

## 🤝 지원 요청

완벽한 구현을 위해 다음 자료가 필요합니다:

1. ✅ **실제 GK2A NetCDF 파일** (Ch04, Ch05 포함)
2. ✅ **공식 Conversion Table**
3. ✅ **Cloud Mask L2 산출물**
4. ✅ **DEM 데이터** (SRTM 또는 ASTER)
5. ⚠️ Calibration 계수 문서
6. ⚠️ 산업열 지역 좌표 리스트





''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
'''''''''''''''' 출력 예시 ''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''
''''''''''''''''''''''''''''''''''''''''''

PS E:\VS python\Wild Fire> python ./2_fire_detection_optical_flow.py "./files" --conversion-table-dir "./conversion_table" --output-dir "./output_fb" --time-delta 2 --flow-method farneback --max-frames 10
발견된 SW038/IR112 pair: 90개
Optical Flow 방법: farneback
시간 간격: 2분
conversion_table: E:\VS python\Wild Fire\conversion_table
매칭된 pair: 10개
첫 프레임: 2025-03-22 14:00 | 마지막 프레임: 2025-03-22 14:18
Optical Flow 시간 간격: 2분 (timestamp 기준 매칭)

처리 중: 202503221400 | gk2aamile1bsw038ko020lc202503221400.nc + gk2aamile1bir112ko020lc202503221400.nc

읽는 중: gk2aamile1bsw038ko020lc202503221400.nc
  → SW038 BT 변환 완료 (range: 226.02 ~ 314.01)

읽는 중: gk2aamile1bir112ko020lc202503221400.nc
  → IR112 BT 변환 완료 (range: 225.26 ~ 294.24)

BTD 계산 완료 (range: -6.74 ~ 28.35)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221400.png

처리 중: 202503221402 | gk2aamile1bsw038ko020lc202503221402.nc + gk2aamile1bir112ko020lc202503221402.nc

읽는 중: gk2aamile1bsw038ko020lc202503221402.nc
  → SW038 BT 변환 완료 (range: 227.12 ~ 314.83)

읽는 중: gk2aamile1bir112ko020lc202503221402.nc
  → IR112 BT 변환 완료 (range: 225.35 ~ 294.24)

BTD 계산 완료 (range: -7.05 ~ 28.95)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221402.png

처리 중: 202503221404 | gk2aamile1bsw038ko020lc202503221404.nc + gk2aamile1bir112ko020lc202503221404.nc

읽는 중: gk2aamile1bsw038ko020lc202503221404.nc
  → SW038 BT 변환 완료 (range: 224.84 ~ 316.00)

읽는 중: gk2aamile1bir112ko020lc202503221404.nc
  → IR112 BT 변환 완료 (range: 225.41 ~ 294.21)

BTD 계산 완료 (range: -7.08 ~ 30.05)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221404.png

처리 중: 202503221406 | gk2aamile1bsw038ko020lc202503221406.nc + gk2aamile1bir112ko020lc202503221406.nc

읽는 중: gk2aamile1bsw038ko020lc202503221406.nc
  → SW038 BT 변환 완료 (range: 226.02 ~ 313.09)

읽는 중: gk2aamile1bir112ko020lc202503221406.nc
  → IR112 BT 변환 완료 (range: 225.53 ~ 294.20)

BTD 계산 완료 (range: -6.67 ~ 27.36)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221406.png

처리 중: 202503221408 | gk2aamile1bsw038ko020lc202503221408.nc + gk2aamile1bir112ko020lc202503221408.nc

읽는 중: gk2aamile1bsw038ko020lc202503221408.nc
  → SW038 BT 변환 완료 (range: 226.02 ~ 312.43)

읽는 중: gk2aamile1bir112ko020lc202503221408.nc
  → IR112 BT 변환 완료 (range: 225.65 ~ 294.23)

BTD 계산 완료 (range: -6.94 ~ 26.58)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221408.png

처리 중: 202503221410 | gk2aamile1bsw038ko020lc202503221410.nc + gk2aamile1bir112ko020lc202503221410.nc

읽는 중: gk2aamile1bsw038ko020lc202503221410.nc
  → SW038 BT 변환 완료 (range: 224.84 ~ 311.63)

읽는 중: gk2aamile1bir112ko020lc202503221410.nc
  → IR112 BT 변환 완료 (range: 225.59 ~ 294.25)

BTD 계산 완료 (range: -7.82 ~ 27.27)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221410.png

처리 중: 202503221412 | gk2aamile1bsw038ko020lc202503221412.nc + gk2aamile1bir112ko020lc202503221412.nc

읽는 중: gk2aamile1bsw038ko020lc202503221412.nc
  → SW038 BT 변환 완료 (range: 226.02 ~ 310.14)

읽는 중: gk2aamile1bir112ko020lc202503221412.nc
  → IR112 BT 변환 완료 (range: 225.74 ~ 294.23)

BTD 계산 완료 (range: -7.69 ~ 25.05)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221412.png

처리 중: 202503221414 | gk2aamile1bsw038ko020lc202503221414.nc + gk2aamile1bir112ko020lc202503221414.nc

읽는 중: gk2aamile1bsw038ko020lc202503221414.nc
  → SW038 BT 변환 완료 (range: 227.12 ~ 309.28)

읽는 중: gk2aamile1bir112ko020lc202503221414.nc
  → IR112 BT 변환 완료 (range: 226.15 ~ 294.21)

BTD 계산 완료 (range: -7.49 ~ 29.26)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221414.png

처리 중: 202503221416 | gk2aamile1bsw038ko020lc202503221416.nc + gk2aamile1bir112ko020lc202503221416.nc

읽는 중: gk2aamile1bsw038ko020lc202503221416.nc
  → SW038 BT 변환 완료 (range: 227.12 ~ 309.30)

읽는 중: gk2aamile1bir112ko020lc202503221416.nc
  → IR112 BT 변환 완료 (range: 226.48 ~ 294.24)

BTD 계산 완료 (range: -7.47 ~ 26.69)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221416.png

처리 중: 202503221418 | gk2aamile1bsw038ko020lc202503221418.nc + gk2aamile1bir112ko020lc202503221418.nc

읽는 중: gk2aamile1bsw038ko020lc202503221418.nc
  → SW038 BT 변환 완료 (range: 230.01 ~ 308.81)

읽는 중: gk2aamile1bir112ko020lc202503221418.nc
  → IR112 BT 변환 완료 (range: 226.54 ~ 294.23)

BTD 계산 완료 (range: -6.94 ~ 26.62)
저장 완료: output_fb\fire_flow_gk2aamile1bsw038ko020lc202503221418.png

완료! 결과는 output_fb에 저장되었습니다.
PS E:\VS python\Wild Fire>