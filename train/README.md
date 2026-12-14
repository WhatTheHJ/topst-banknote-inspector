# train/ — 학습 · 평가셋 · ONNX · NPU 변환

스크립트와 설정만 Git에 올린다. `.pt`, `.onnx`, `.enlight`, `.so`, 데이터셋(`train/data/` 내부 파일), 학습·내보내기 산출물(`runs/`, `exports/`, `.ultralytics/`, `snapshots/`)은 올리지 않는다.
`aig/` 담당에게 모델을 넘길 때 입력 크기, 정규화, 클래스 순서, 모델 버전을 함께 넘긴다 (**IF-06**).

---

## 1. 규격 및 NPU 구조 ([docs/project.md](../docs/project.md) 기준)

- **시스템 토폴로지**: `[웹캠] → [Pi 5 : 영상 송출] → [AI-G : NPU 추론 + 판정] → (MQTT) → [D3-G : 브로커 + SQLite]`
- **교환 판정 기준 (한국은행 / IF-03)**:
  - `full`: 잔존 면적 `≥ 75%` (`0.75` 이상, 액면 전액)
  - `half`: `40% ≤ 잔존 면적 < 75%` (`0.40 ~ 0.75`, 액면 절반)
  - `void`: `< 40%` (`0.40` 미만, 0원)
  - `unknown`: 권종 미판별 시 0원
- **고정 8클래스 순서 (IF-06)**: `0: 1000_F`, `1: 1000_B`, `2: 5000_F`, `3: 5000_B`, `4: 10000_F`, `5: 10000_B`, `6: 50000_F`, `7: 50000_B`
- **TOPST AI-G (EnlightSDK) 2단계 구조**:
  - **1단계 (`stage1_yolo/`)**: `YOLOv5 / YOLOv8 Detect` (`--type obj --dfl-reg-max 16`, 8클래스 검출)
  - **2단계 (`stage2_ratio/`)**: 1단계 BBox를 여백 포함 크롭·레터박스(`256×256` 또는 `192×192`, 회색 `114` 패딩)해 단일 텐서 `(1, 4)` (`[remaining_ratio, logit_void, logit_half, logit_full]`) 를 출력하는 표준 CNN (`ResNet18` / `MobileNetV2`)

---

## 2. 최종 선정 모델 및 선정 근거

**초경량 우선 조합**은 **`1단계: yolov8n @ 512 (INT8)` + `2단계: mobilenet_v2 @ 256` + `조건부 게이팅`** 입니다.

- **전체 모델 용량**: `48.9MB` (`yolov8n 6.2 + resnet18 42.7`) → **`14.9MB`** (`yolov8n 6.2 + mobilenet_v2 8.7`, **-70%**, 1단계 INT8 시 **`~12.1MB`**)
- **1단계 연산량**: FLOPs **`-36%`** (`512` 해상도)
- **성능 유지**: 1단계 `mAP50 0.9998` / 네거티브 오탐 `0%`, 2단계 `MAE 0.0375` / `Grade Acc 87.2%`

### 1) 1단계 백본: `yolov8n` (vs `yolov5nu`)
- 모델 크기(`5.3MB` vs `6.2MB`)와 추론 속도(`2.17ms` vs `2.20ms`, 약 `321 FPS`)는 거의 동일하지만, **`mAP50-95`는 `yolov8n(0.9702)`이 `yolov5nu(0.9530)`보다 +1.72%p 더 높았습니다.**
- 1단계 박스가 지폐에 정확히 밀착될수록 2단계 크롭(ROI) 품질이 좋아지므로 속도 손실 없이 정밀도가 높은 `yolov8n`을 선택했습니다.

### 2) 1단계 입력 해상도: `512` (vs `416` / `640`)
| 해상도 | 상대 FLOPs | mAP50-95 | 추론(ms) | FPS |
|---:|---:|---:|---:|---:|
| `416` | 0.42x (-58%) | 0.9795 | 1.21 | 517.8 |
| **`512`** | **0.64x (-36%)** | **0.9863 (최고)** | **1.56** | **409.3** |
| `640` | 1.00x | 0.9702 | 2.20 | 306.2 |

- `640 → 512`로 줄여 연산량은 **36% 감소**, 속도는 **1.34배 향상**되면서도 `mAP50-95`는 **+1.61%p 올라 전 해상도 중 1위**를 기록했습니다.
- *(NPU 처리량이 극도로 빠듯할 경우 `416`도 오탐 `0%`·`mAP50-95 0.9795`로 대안 가능)*

### 3) 1단계 양자화: 풀 INT8
- `FP32 ONNX (12.19MB)` → `INT8 Conv (3.41MB)`로 **크기를 72% 줄여도** 정확도는 `99.0% → 98.8%`(-0.2%p), 네거티브 오탐 `0.0%`, `Mean IoU 0.9788`로 손실이 거의 없었습니다.

### 4) 2단계 백본 · 해상도: `mobilenet_v2:256` (vs `resnet18` / `mobilenet_v2:192`)
| 구성 | 파라미터 | 크기 | Test MAE | Grade Acc | CPU(ms) |
|---|---:|---:|---:|---:|---:|
| `resnet18:256` | 11.18M | 42.7MB | 0.0375 | 88.0% | 16.20 |
| `resnet18:192` | 11.18M | 42.7MB | 0.0355 | 88.5% | 11.11 |
| **`mobilenet_v2:256`** | **2.23M** | **8.7MB** | **0.0375** | **87.2%** | **13.14** |
| `mobilenet_v2:224` | 2.23M | 8.7MB | 0.0378 | 86.5% | 11.89 |
| `mobilenet_v2:192` | 2.23M | 8.7MB | 0.0387 | 85.5% | 10.71 |

1. **`resnet18` → `mobilenet_v2`**: 파라미터(`-80%`)와 용량(`42.7MB → 8.7MB`, **1/5 크기**)을 크게 줄이면서도 `256` 해상도 기준 **`MAE(0.0375)`가 `resnet18:256`과 동일**했습니다.
2. **`192`가 아닌 `256` 선택**: `192`는 `2.43ms` 더 빠르지만 등급 정확도가 `87.2% → 85.5%`(-1.7%p)로 하락했습니다. Depthwise Conv 구조상 저해상도 세부 무늬·절단 경계 손실에 민감하므로 `mobilenet_v2:256`이 최적점입니다.

### 5) 2단계 정밀도 및 실행 최적화
- **2단계 양자화 주의**: 회귀 모델은 단순 INT8 PTQ 시 `Grade Acc`가 `-3.8~5.2%p` 하락하므로(`40%`/`75%` 경계 민감), 이미 `8.7MB`로 가벼운 `mobilenet_v2:256`은 **ONNX FP32/FP16 또는 최종 회귀 헤드 FP32 혼합 정밀도**를 권장합니다.
- **조건부 게이팅(`--gate-stable 3`) + 중앙값 필터(`--smooth 5`)**: 지폐가 정지 상태(`IoU ≥ 0.90`)일 때 3프레임마다 1회만 2단계를 실행해 AI-G 보드 부하를 약 1/3로 줄이고 판정 흔들림을 억제합니다.

---

## 3. 폴더 구성

```text
train/
├── README.md
├── pipeline_infer.py                  # 1+2단계 통합 이미지 추론 및 시각화
├── data/                              # 데이터 저장소 (폴더 구조 .gitkeep 만 Git 포함)
│   ├── raw/                           # 원본 Roboflow zip
│   ├── references/                    # 방향 정렬 기준 템플릿 ({권종}_{F|B}.png)
│   ├── backgrounds/                   # 실물 배경 이미지
│   └── processed/                     # normalized/, damaged/, review/
├── preprocess/                        # 데이터 전처리 · 손상 합성
│   ├── banknote_normalizer/           # 정상 지폐 추출 · 투시 보정(4 px/mm) · 방향 정렬 · 중복 제거
│   ├── damage_generator/              # 손상 합성(decay/burn/corner/tear/cut) + 노화 + 실사 + 하드 네거티브 + YOLO 라벨 생성
│   ├── extract_real_backgrounds.py    # 원본 zip에서 비지폐 실물 배경 추출 → data/backgrounds/
│   ├── configs/                       # normalize.yaml, damage.yaml, denominations.yaml
│   └── tests/                         # 전처리·손상 합성 단위 테스트
├── stage1_yolo/                       # 1단계 YOLO 검출 학습 · 추론 · ONNX 내보내기 · 버전 비교 벤치마크
├── stage2_ratio/                      # 2단계 잔존 비율 회귀 · 환불 등급 학습 · ONNX 내보내기 · 단위 테스트
├── experiments/                       # 해상도(exp1), 경량 백본(exp2), INT8 양자화(exp3), 지식 증류(exp4) 실험
└── research_report/                   # 실험 종합 보고서, 시각화 차트(assets/), 원본 표(tables/)
```

- 각 모듈의 세부 실행 옵션은 [preprocess/README.md](preprocess/README.md), [stage1_yolo/README.md](stage1_yolo/README.md), [stage2_ratio/README.md](stage2_ratio/README.md), [experiments/README.md](experiments/README.md) 및 [research_report/research_report.md](research_report/research_report.md) 를 참고한다.

---

## 4. 실험 리포트 (`train/research_report/`)

5가지 비교·최적화 실험의 전체 보고서와 근거 자료는 아래 폴더에 정리되어 있습니다.

- **종합 보고서**: [research_report/research_report.md](research_report/research_report.md)
- **시각화 자료 (`research_report/assets/`)**:
  - 데이터 검수: `damaged_preview.jpg`, `negatives_preview.jpg`
  - 실험 비교 차트: `benchmark_charts.png`, `exp1_charts.png`, `exp2_charts.png`, `exp3_charts.png`, `exp4_charts.png`
  - 학습 곡선·혼동 행렬: `stage1_yolov8n_512_results.png`, `stage1_yolov8n_512_confusion_matrix.png`, `stage2_mobilenetv2_256_results.png`, `stage2_resnet18_192_results.png`
  - 추론 그리드: `test_pred_grid.jpg`, `unseen_pred_grid.jpg`
- **원본 수치 표 (`research_report/tables/`)**:
  - `benchmark_results.csv`, `exp1_results.csv`, `exp2_results.csv`, `exp3_results.csv`, `exp4_results.json`

---

## 5. 경로 및 개발 주의 규칙

1. **상대 경로 기준**: 모든 설정 파일과 스크립트의 상대 경로는 `train/` 기준(`data/processed/...`, `data/backgrounds/`)으로 해석한다.
2. **좌우/상하 반전 증강 금지**: 1·2단계 모두 `fliplr: 0.0`, `flipud: 0.0` 유지 (문자·초상 반전으로 인한 오분류 방지).
3. **Windows 한글/공백 경로 보호**: OpenCV 파일 입출력 시 `cv2.imread`/`cv2.imwrite` 대신 `np.fromfile` + `cv2.imdecode`, `cv2.imencode` + `Path.write_bytes` 를 사용한다.
4. **Ultralytics 설정 경로 고정**: `import ultralytics` 전에 `YOLO_CONFIG_DIR` 을 `train/.ultralytics` 로 고정한다.
5. **2단계 네거티브 필터링**: `labels/{split}.jsonl` 에는 하드 네거티브(`is_negative: true`, `verdict: "none"`)가 포함되므로 2단계 로더(`stage2_ratio/dataset.py`)에서 이를 제외한다.

---

## 6. 빠른 실행 명령

```powershell
# 1) 전처리·손상 합성 단위 테스트
cd train/preprocess
python -m pytest tests -v

# 2) 실물 배경 추출 (선택, train/data/backgrounds/ 저장)
python extract_real_backgrounds.py --max-images 200

# 3) 손상 데이터셋 + 하드 네거티브 + YOLO 라벨 생성
python -m damage_generator run --overwrite

# 4) 2단계 단위 테스트 (torch/torchvision 환경)
cd ..
python stage2_ratio/test_stage2.py

# 5) 1·2단계 학습 및 TOPST AI-G ONNX 내보내기
python stage1_yolo/train.py
python stage2_ratio/train.py
python stage1_yolo/export_aig.py --weights runs/stage1_yolo/yolov8n_banknote_v1/weights/best.pt --imgsz 512 --out-dir exports/aig_stage1_512
python stage2_ratio/export_aig.py --weights runs/stage2_ratio/resnet18_ratio_v1/weights/best.pt --out-dir exports/aig_stage2_r18_256

# 6) 1+2단계 통합 이미지 추론
python pipeline_infer.py --source data/processed/damaged/images/test --balanced --max-images 16
```