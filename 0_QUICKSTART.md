# 빠른 시작 가이드

## 🚀 5분 안에 시작하기

### 1단계: 설치
```bash
# 필수 패키지 설치
pip install -r requirements.txt

# Optical Flow 고급 기능 (선택)
pip install opencv-contrib-python
```

### 2단계: Conversion Table 준비
```bash
# 변환 테이블 생성 (권장)
python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table
```

또는 실제 Conversion Table 다운로드 후:
```bash
mkdir -p conversion_table
# 파일을 conversion_table/ 디렉토리에 복사
```

### 3단계: 데이터 준비
```bash
# NetCDF 파일을 data 디렉토리에 복사
mkdir -p data
# gk2a_ami_le1b_*.nc 파일들을 여기에 복사
```

### 4단계: 실행!

#### 옵션 A: 예제 스크립트 (추천)
```bash
python run_examples.py
```
대화형 메뉴에서 원하는 예제를 선택하세요.

#### 옵션 B: 커맨드라인
```bash
# 기본 실행
python fire_detection_optical_flow.py ./data

# Optical Flow 방법 변경
python fire_detection_optical_flow.py ./data --flow-method lucas-kanade

# 출력 디렉토리 지정
python fire_detection_optical_flow.py ./data --output-dir ./my_results
```

## 📊 예상 결과

실행 후 `output/` 디렉토리에 다음과 같은 파일들이 생성됩니다:

```
output/
├── fire_flow_gk2a_ami_le1b_sw038_fd020ge_202301010300.png
├── fire_flow_gk2a_ami_le1b_sw038_fd020ge_202301010302.png
└── ...
```

각 이미지는 4분할 구조:
```
┌──────────────┬──────────────┐
│   SW038      │   IR112      │  
│  (단파적외)   │  (열적외)     │
├──────────────┼──────────────┤
│   BTD        │ Optical Flow │
│ (온도차이)    │  (화재이동)   │
└──────────────┴──────────────┘
```

## 🔧 문제 해결

### Q1: "No module named 'cv2'"
```bash
pip install opencv-python
```

### Q2: "TV-L1 not found"
```bash
pip uninstall opencv-python
pip install opencv-contrib-python
```

### Q3: Conversion Table 오류
```bash
# 변환 테이블 재생성
python 1_extract_conversion_table.py <gk2a_conversion_table.xlsx> --output-dir ./conversion_table
```

### Q4: NetCDF 파일이 없음
실제 GK2A L1B 데이터를 다운로드하거나, 예제 스크립트의 시뮬레이션 모드를 사용하세요:
```bash
python run_examples.py
# → "1. 간단한 산불탐지" 선택
```

## 📖 더 자세한 정보

- 전체 문서: `README.md`
- 알고리즘 상세: ATBD 문서 참조
- 예제 코드: `run_examples.py`

## 💡 다음 단계

1. **실제 데이터로 테스트**
   - GK2A L1B NetCDF 파일 다운로드
   - 여러 시간대 데이터로 시계열 분석

2. **파라미터 튜닝**
   - `FireDetector.THRESHOLDS` 수정
   - 주야간 임계값 조정

3. **성능 최적화**
   - Sparse optical flow 사용 (Lucas-Kanade)
   - 영역 크기 축소
   - 병렬 처리 추가

4. **결과 분석**
   - 탐지율 계산
   - 오탐지 분석
   - Flow 패턴 연구

## 🎯 빠른 팁

| 목적 | 설정 |
|------|------|
| 빠른 처리 | `--flow-method lucas-kanade` 또는 `dis` |
| 고품질 flow | `--flow-method tvl1` 또는 `deepflow` |
| 큰 움직임 포착 | `--time-delta 10` (10분 간격) |
| 메모리 절약 | Lucas-Kanade + sparse flow |

Happy Fire Detecting! 🔥🛰️
