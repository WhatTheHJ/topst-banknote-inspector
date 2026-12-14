# train/ — 학습 · 평가셋 · ONNX · NPU 변환

스크립트와 설정만 올린다. `.pt` `.onnx` `net.so` 와 학습 결과(`runs/`)는 Git에 올리지 않는다.
aig 담당에게 모델을 넘길 때 입력 크기, 클래스 순서, 모델 버전을 함께 넘긴다 (IF-06).

---

## 최종 선정 모델 및 선정 근거

**초경량 우선 조합**은 **`1단계: yolov8n @ 512 (INT8)` + `2단계: mobilenet_v2 @ 256` + `조건부 게이팅`** 입니다.

- **전체 모델 용량**: `48.9MB` (`yolov8n 6.2 + resnet18 42.7`) → **`14.9MB`** (`yolov8n 6.2 + mobilenet_v2 8.7`, **-70%**, 1단계 INT8 시 **`~12.1MB`**)
- **1단계 연산량**: FLOPs **`-36%`** (`512` 해상도)
- **성능 유지**: 1단계 `mAP50 0.9998` / 네거티브 오탐 `0%`, 2단계 `MAE 0.0375` / `Grade Acc 87.2%`

### 1. 1단계 백본: `yolov8n` (vs `yolov5nu`)
- 모델 크기(`5.3MB` vs `6.2MB`)와 추론 속도(`2.17ms` vs `2.20ms`, 약 `321 FPS`)는 거의 동일하지만, **`mAP50-95`는 `yolov8n(0.9702)`이 `yolov5nu(0.9530)`보다 +1.72%p 더 높았습니다.**
- 1단계 박스가 지폐에 정확히 밀착될수록 2단계 크롭(ROI) 품질이 좋아지므로 속도 손실 없이 정밀도가 높은 `yolov8n`을 선택했습니다.

### 2. 1단계 입력 해상도: `512` (vs `416` / `640`)
| 해상도 | 상대 FLOPs | mAP50-95 | 추론(ms) | FPS |
|---:|---:|---:|---:|---:|
| `416` | 0.42x (-58%) | 0.9795 | 1.21 | 517.8 |
| **`512`** | **0.64x (-36%)** | **0.9863 (최고)** | **1.56** | **409.3** |
| `640` | 1.00x | 0.9702 | 2.20 | 306.2 |

- `640 → 512`로 줄여 연산량은 **36% 감소**, 속도는 **1.34배 향상**되면서도 `mAP50-95`는 **+1.61%p 올라 전 해상도 중 1위**를 기록했습니다.
- *(NPU 처리량이 극도로 빠듯할 경우 `416`도 오탐 `0%`·`mAP50-95 0.9795`로 대안 가능)*

### 3. 1단계 양자화: 풀 INT8
- `FP32 ONNX (12.19MB)` → `INT8 Conv (3.41MB)`로 **크기를 72% 줄여도** 정확도는 `99.0% → 98.8%`(-0.2%p), 네거티브 오탐 `0.0%`, `Mean IoU 0.9788`로 손실이 거의 없었습니다.

### 4. 2단계 백본 · 해상도: `mobilenet_v2:256` (vs `resnet18` / `mobilenet_v2:192`)
| 구성 | 파라미터 | 크기 | Test MAE | Grade Acc | CPU(ms) |
|---|---:|---:|---:|---:|---:|
| `resnet18:256` | 11.18M | 42.7MB | 0.0375 | 88.0% | 16.20 |
| `resnet18:192` | 11.18M | 42.7MB | 0.0355 | 88.5% | 11.11 |
| **`mobilenet_v2:256`** | **2.23M** | **8.7MB** | **0.0375** | **87.2%** | **13.14** |
| `mobilenet_v2:224` | 2.23M | 8.7MB | 0.0378 | 86.5% | 11.89 |
| `mobilenet_v2:192` | 2.23M | 8.7MB | 0.0387 | 85.5% | 10.71 |

1. **`resnet18` → `mobilenet_v2`**: 파라미터(`-80%`)와 용량(`42.7MB → 8.7MB`, **1/5 크기**)을 크게 줄이면서도 `256` 해상도 기준 **`MAE(0.0375)`가 `resnet18:256`과 동일**했습니다.
2. **`192`가 아닌 `256` 선택**: `192`는 `2.43ms` 더 빠르지만 등급 정확도가 `87.2% → 85.5%`(-1.7%p)로 하락했습니다. Depthwise Conv 구조상 저해상도 세부 무늬·절단 경계 손실에 민감하므로 `mobilenet_v2:256`이 최적점입니다.

### 5. 2단계 정밀도 및 실행 최적화
- **2단계 양자화 주의**: 회귀 모델은 단순 INT8 PTQ 시 `Grade Acc`가 `-3.8~5.2%p` 하락하므로(`40%`/`75%` 경계 민감), 이미 `8.7MB`로 가벼운 `mobilenet_v2:256`은 **ONNX FP32/FP16 또는 최종 회귀 헤드 FP32 혼합 정밀도**를 권장합니다.
- **조건부 게이팅(`--gate-stable 3`) + 중앙값 필터(`--smooth 5`)**: 지폐가 정지 상태(`IoU ≥ 0.90`)일 때 3프레임마다 1회만 2단계를 실행해 AI-G 보드 부하를 약 1/3로 줄이고 판정 흔들림을 억제합니다.

---

## 실험 리포트 (`train/research_report/`)

5가지 비교·최적화 실험의 전체 보고서와 근거 자료는 아래 폴더에 정리되어 있습니다.

- **종합 보고서**: [research_report/research_report.md](research_report/research_report.md)
- **시각화 자료 (`research_report/assets/`)**:
  - 데이터 검수: `damaged_preview.jpg`, `negatives_preview.jpg`
  - 실험 비교 차트: `benchmark_charts.png`, `exp1_charts.png`, `exp2_charts.png`, `exp3_charts.png`, `exp4_charts.png`
  - 학습 곡선·혼동 행렬: `stage1_yolov8n_512_results.png`, `stage1_yolov8n_512_confusion_matrix.png`, `stage2_mobilenetv2_256_results.png`, `stage2_resnet18_192_results.png`
  - 추론 그리드: `test_pred_grid.jpg`, `unseen_pred_grid.jpg`
- **원본 수치 표 (`research_report/tables/`)**:
  - `benchmark_results.csv`, `exp1_results.csv`, `exp2_results.csv`, `exp3_results.csv`, `exp4_results.json`
