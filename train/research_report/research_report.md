# 손상 지폐 판별 및 잔존 면적 환불 추정 연구·최적화 종합 보고서

> **휴대용 보고서 번들 안내**: 이 폴더(`train/research_report/`)의 모든 이미지(`assets/`)와 수치 표(`tables/`)는 상대 경로로 연결되어 있어, 다른 폴더·PC·Git 저장소로 그대로 복사해 열람하거나 발표/문서 작업에 바로 활용하실 수 있습니다.

---

## 1. 핵심 요약 및 최종 추천 구성 (`RPi × 2 → TOPST D3 → TOPST AI-G × 1`)

한국은행 손상화폐 교환 기준(잔존 면적 `≥ 75%` 전액, `40% ~ 75%` 반액, `< 40%` 무효)을 **TOPST AI-G NPU** 단일 보드에서 실시간 처리하기 위해, **1단계(위치·권종·면 검출)** 와 **2단계(잔존 비율·환불 등급 판정)** 로 분리된 경량 파이프라인을 설계하고 5가지 비교·최적화 실험을 수행했습니다.

| 배포 목표 | 1단계 모델 | 2단계 모델 | 전체 모델 크기 | 핵심 근거 |
|---|---|---|---|---|
| **초경량 우선 (추천)** | **`yolov8n @ 512`** (INT8 가능) | **`mobilenet_v2 @ 256`** | `14.9 MB` (1단계 INT8 시 **`~12.1 MB`**) | 기존(`48.9MB`) 대비 **용량 -70%**, 1단계 FLOPs **-36%**, `mAP50 0.9998`, `MAE 0.0375` 유지 |
| **정확도 우선** | **`yolov8n @ 512`** | **`resnet18 @ 192`** | `48.9 MB` | 최고 2단계 정밀도(`MAE 0.0355`, `Grade Acc 88.5%`), CPU `16.20ms → 11.11ms` (-31%) |

```mermaid
flowchart LR
    R1["RPi #1 + Cam (640x480 JPEG)"] -->|node_id=rpi1| D3["TOPST D3 (최신 1장 버퍼 + 노드별 스무딩)"]
    R2["RPi #2 + Cam (640x480 JPEG)"] -->|node_id=rpi2| D3
    D3 -->|단일 순차 요청| S1["Stage 1: YOLOv8n @ 512 (TOPST AI-G NPU)"]
    S1 -->|BBox + 8클래스 권종/면| G{"안정화 게이팅 (--gate-stable)"}
    G -->|ROI 256/192 Letterbox| S2["Stage 2: MobileNetV2 @ 256 / ResNet18 @ 192"]
    S2 -->|remaining_ratio + 환불등급| D3
```

---

## 2. 데이터셋 구축 및 사각형 오탐 방지 설계

정제된 정상 지폐 템플릿 4,224장(`4 px/mm`)을 `(dataset, original_file)` 단위로 먼저 분할해 사진 누수를 차단한 뒤, 6종 손상 연산(`intact`, `straight_cut`, `ragged_tear`, `corner_cut`, `burn`, `hole`)과 **비지폐 사각형 하드 네거티브 1,200장**(종이·영수증·카드·노트/스마트폰·패턴 사각형·빈 배경)을 합성해 **총 5,200장**(`train 4,160 / val 520 / test 520`)을 구축했습니다.

| 손상 지폐 양성 샘플 예시 | 비지폐 사각형 하드 네거티브 예시 |
|---|---|
| ![손상 지폐 합성 및 방해물 미리보기](assets/damaged_preview.jpg) | ![비지폐 사각형 하드 네거티브 미리보기](assets/negatives_preview.jpg) |

---

## 3. 1단계 AI-G 호환 YOLO 아키텍처 비교 (`YOLOv5` vs `YOLOv8`)

Telechips EnlightSDK(`converter.py`, `tcnnapp`)가 공식 지원하는 `--yolo-version v5 / v8` Detect 모델 6종을 동일 조건(`imgsz=640`, `50 epochs`, `fliplr=0.0`, `seed=42`, RTX 4060)에서 비교했습니다. ([원본 표: benchmark_results.csv](tables/benchmark_results.csv))

| Model | Params(M) | Size(MB) | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov5nu.pt` | 2.64 | 5.3 | 0.9887 | 0.9876 | 0.9970 | 0.9530 | **2.17** | 321.6 | 0.0% (0/120) |
| `yolov5su.pt` | 9.12 | 17.7 | 0.9831 | 0.9824 | 0.9969 | 0.9550 | 4.07 | 203.8 | 0.0% (0/120) |
| `yolov5mu.pt` | 25.07 | 48.1 | 0.9848 | **0.9951** | 0.9945 | 0.9775 | 9.39 | 96.0 | 0.0% (0/120) |
| **`yolov8n.pt`** | 3.14 | 6.2 | 0.9874 | 0.9886 | 0.9991 | **0.9702** | 2.20 | **321.8** | **0.0% (0/120)** |
| `yolov8s.pt` | 11.14 | 21.5 | 0.9843 | 0.9827 | 0.9941 | 0.9745 | 4.52 | 183.6 | 0.0% (0/120) |
| **`yolov8m.pt`** | 25.86 | 49.6 | **0.9961** | 0.9933 | **0.9996** | **0.9910** | 10.68 | 86.9 | 0.0% (0/120) |

![YOLO 아키텍처별 정확도, 속도, 오탐률 비교](assets/benchmark_charts.png)

---

## 4. 최적화 실험 1 — 입력 해상도 최적화 (`416 / 512 / 640`)

([원본 표: exp1_results.csv](tables/exp1_results.csv))

| Model | imgsz | Rel FLOPs | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n.pt` | 416 | **0.42x** | 0.9888 | 0.9844 | 0.9962 | 0.9795 | **1.21** | **517.8** | 0.0% (0/120) |
| **`yolov8n.pt`** | **512** | **0.64x** | **0.9912** | **0.9945** | **0.9998** | **0.9863** | **1.56** | **409.3** | **0.0% (0/120)** |
| `yolov8n.pt` | 640 | 1.00x | 0.9874 | 0.9886 | 0.9991 | 0.9702 | 2.20 | 306.2 | 0.0% (0/120) |

![입력 해상도별 정확도 및 추론 속도 비교](assets/exp1_charts.png)

| `yolov8n @ 512` 학습 곡선 | `yolov8n @ 512` 혼동 행렬 |
|---|---|
| ![yolov8n 512 학습 곡선](assets/stage1_yolov8n_512_results.png) | ![yolov8n 512 혼동 행렬](assets/stage1_yolov8n_512_confusion_matrix.png) |

---

## 5. 최적화 실험 2 — 2단계 경량 백본 및 ROI 해상도 비교

([원본 표: exp2_results.csv](tables/exp2_results.csv))

| Spec | Params(M) | Size(MB) | Test MAE | Test RMSE | Within 5% | Grade Acc | CPU(ms) | GPU(ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet18:256` | 11.18 | 42.7 | 0.0375 | 0.0485 | **73.5%** | 88.0% | 16.20 | **2.20** |
| **`resnet18:192`** | 11.18 | 42.7 | **0.0355** | **0.0480** | 71.5% | **88.5%** | 11.11 | 2.70 |
| **`mobilenet_v2:256`** | **2.23** | **8.7** | 0.0375 | 0.0494 | 71.2% | 87.2% | 13.14 | 4.12 |
| `mobilenet_v2:224` | 2.23 | 8.7 | 0.0378 | 0.0512 | 70.5% | 86.5% | 11.89 | 3.97 |
| `mobilenet_v2:192` | 2.23 | 8.7 | 0.0387 | 0.0518 | 72.2% | 85.5% | **10.71** | 3.94 |

![2단계 백본별 속도, 등급 정확도 및 모델 크기 비교](assets/exp2_charts.png)

| `mobilenet_v2 @ 256` 학습 곡선 | `resnet18 @ 192` 학습 곡선 |
|---|---|
| ![mobilenet_v2 256 학습 곡선](assets/stage2_mobilenetv2_256_results.png) | ![resnet18 192 학습 곡선](assets/stage2_resnet18_192_results.png) |

---

## 6. 최적화 실험 3 — FP32 vs INT8 정적 양자화(PTQ) 비교

([원본 표: exp3_results.csv](tables/exp3_results.csv))

### 1단계 (`YOLOv8n` Conv INT8, CPU ONNXRuntime, Test 520장)
| Variant | Size(MB) | CPU(ms) | Pos Top1 Acc | Neg FP Rate | Agree vs FP32 | Mean IoU vs FP32 |
|---|---:|---:|---:|---:|---:|---:|
| `FP32_ONNX` | 12.19 | 19.50 | **99.0%** | 0.0% | 100.0% | 1.0000 |
| `INT8_Conv_random(50)` | **3.41** | 21.23 | **98.8%** | 0.0% | 99.0% | 0.9788 |
| `INT8_Conv_balanced(144)` | **3.41** | 21.41 | **98.5%** | 0.0% | 99.2% | 0.9773 |

### 2단계 (`ResNet18` QDQ INT8, CPU ONNXRuntime, Test 400장)
| Variant | Size(MB) | CPU(ms) | MAE | RMSE | Within 5% | Grade Acc | MAE vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FP32_PyTorch` | 42.71 | 16.17 | **0.0377** | 0.0481 | 71.5% | **89.0%** | 0.00000 |
| `FP32_ONNX` | 42.64 | 6.97 | **0.0377** | 0.0481 | 71.5% | **89.0%** | 0.00000 |
| `INT8_random(50)` | **10.78** | 3.14 | 0.0465 | 0.0613 | 62.3% | 83.8% | 0.03316 |
| `INT8_balanced(144)` | **10.78** | **3.11** | 0.0573 | 0.0687 | 48.0% | 85.2% | 0.04396 |

![1단계 및 2단계 FP32 vs INT8 양자화 비교](assets/exp3_charts.png)

---

## 7. 최적화 실험 4 — 지식 증류 (`YOLOv8m` Teacher → `YOLOv8n` Student)

([원본 JSON: exp4_results.json](tables/exp4_results.json))

| Role / Model | Params(M) | Size(MB) | Precision | Recall | mAP50 | mAP50-95 | Infer(ms) | FPS | Neg FP Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Teacher (YOLOv8m)` | 25.86 | 49.6 | 0.9961 | 0.9933 | 0.9996 | **0.9910** | 11.17 | 82.2 | 0.0% (0/120) |
| `Student Baseline (YOLOv8n)` | 3.14 | 6.2 | 0.9874 | **0.9886** | **0.9991** | 0.9702 | **2.06** | **323.9** | 0.0% (0/120) |
| **`Student KD (YOLOv8n)`** | 3.14 | 6.2 | **0.9886** | 0.9880 | 0.9984 | **0.9718** | 2.29 | 306.3 | 0.0% (0/120) |

![지식 증류 Teacher vs Baseline vs Student KD 비교](assets/exp4_charts.png)

---

## 8. 추론 시각 검증 (합성 테스트셋 vs 미학습 실물 이미지)

| 합성 테스트셋 추론 (`processed/damaged/images/test`) | 미학습 실물 이미지 추론 (`damaged/images/test`) |
|---|---|
| ![합성 테스트셋 추론 결과](assets/test_pred_grid.jpg) | ![미학습 실물 이미지 추론 결과](assets/unseen_pred_grid.jpg) |

---

## 9. 초경량 조합(`yolov8n @ 512` + `mobilenet_v2 @ 256`) 선택 근거 요약

1. **1단계 백본 `yolov8n` 선택 근거**: `yolov5nu`와 동일한 속도(`2.20ms` vs `2.17ms`)에서 `mAP50-95`가 **+1.72%p** 높아 2단계 크롭 품질이 우수합니다.
2. **1단계 해상도 `512` 선택 근거**: `640` 대비 FLOPs를 **36% 줄이고 1.34배 가속**(`1.56ms / 409.3 FPS`)하면서도 `mAP50-95`가 오히려 **+1.61%p 향상(`0.9863`)** 되었습니다.
3. **1단계 풀 INT8 적용 근거**: `12.19MB → 3.41MB`(-72%) 축소에도 정확도 하락이 `-0.2%p`(`99.0% → 98.8%`)에 불과합니다.
4. **2단계 `mobilenet_v2 @ 256` 선택 근거**: `resnet18` 대비 파라미터(`-80%`)와 크기(`42.7MB → 8.7MB`, **1/5**)를 대폭 줄이면서도 `256` 해상도에서 기존 `resnet18:256`과 동일한 `MAE 0.0375`를 유지합니다 (`192`로 더 낮추면 등급 정확도가 `87.2% → 85.5%`로 하락하므로 `256` 유지가 최적).
5. **2단계 정밀도 및 게이팅 근거**: 회귀 모델은 단순 INT8 PTQ 시 경계 등급 정확도가 하락(`89.0% → 85.2%`)하므로 FP32/혼합 정밀도를 유지하고, 대신 `--gate-stable 3` 조건부 게이팅과 `--smooth 5` 중앙값 필터로 다중 보드 환경의 연산량과 흔들림을 동시에 잡습니다.

---

## 10. 실환경 도메인 보강 파인튜닝 및 TOPST AI-G 실보드 포팅 검증

### 10.1 초경량 최종 배포 조합 ONNX 내보내기
보고서 실험(Exp 1~3) 결과를 바탕으로 확정한 초경량 조합의 정적 ONNX(`opset=12`) 및 보정 패키지를 생성했습니다.
- **1단계 (`yolov8n @ 512`, AI-G NPU INT8 대상)**: `yolov8n_512_ft2_imgsz512_opset12.onnx` (`12.1 MB` FP32 ONNX, 보정 이미지 144장, [1단계 Export 메타](tables/stage1_aig_export_info.json))
- **2단계 (`mobilenet_v2 @ 256`, D3-G CPU FP32 유지)**: `mobilenet_v2_256_mobilenet_v2_imgsz256_opset12.onnx` (`8.7 MB` FP32 ONNX, `ort max_abs_diff = 4.77e-06`, 보정 이미지 150장, [2단계 Export 메타](tables/stage2_aig_export_info.json)) — Exp 3의 순수 INT8 회귀 오차 분석에 따라 추가 재학습 없이 FP32로 유지합니다.

### 10.2 실물 웹캠 오탐·색상 보강 1·2차 데이터셋 및 파인튜닝 (`yolov8n_512_ft` → `yolov8n_512_ft2`)
실물 웹캠 테스트에서 확인된 **검은 배경 천원 오분류**와 **만원 옆 주황색 물체 오탐**을 잡기 위해 데이터셋을 `5,200장 → 5,600장`으로 보강했고, 이어서 1차 보강 시 확인된 **과도한 색온도·HSV 이중 왜곡**을 교정했습니다. ([데이터셋 요약 JSON](tables/damaged_summary_v2.json))

- **1차 도메인 보강 (`yolov8n_512_ft`, 20 epochs)**:
  - 검은/차콜 무광 배경(`_dark_matte_background`, 24%) + 실물 배경 200장(`real_backgrounds`, 35%) 연결
  - 주황·노랑·파랑·초록·피부톤 유채색 비지폐 물체(`_make_vivid_color_object`) 추가, 하드 네거티브 비율 `0.30 → 0.40` (1,600장) 및 양성 주변 방해물 확률 `0.35 → 0.50` 상향
- **2차 색상 정상화 및 온전 지폐 강화 (`yolov8n_512_ft2`, 35 epochs, 최종 1단계 모델)**:
  - `color_temp_shift: 24.0 → 8.0`, `saturation_range: [0.85, 1.15]`, YOLO `hsv_h: 0.015 → 0.004`, `hsv_s: 0.4 → 0.20`, `hsv_v: 0.4 → 0.30` 로 축소해 권종 간 변색 차단
  - 온전 지폐(`intact`) 비율을 약 2배 상향(`15.7% → 29.25%`, 총 `1,193장`), `mosaic: 0.5 → 0.25`, `blur_prob: 0.35`, 유채색 네거티브 `890개` 유지 (`pytest` 26/26 통과)

| 보강된 손상 지폐 양성 샘플 (`5,600장`) | 유채색·검은 배경 하드 네거티브 샘플 (`1,600장`) |
|---|---|
| ![보강 손상 지폐 샘플 미리보기](assets/damaged_preview_v2.jpg) | ![보강 하드 네거티브 미리보기](assets/negatives_preview_v2.jpg) |

#### 1단계 버전별 성능 비교 ([원본 표: stage1_finetune_comparison.csv](tables/stage1_finetune_comparison.csv))

| 모델 버전 | 데이터셋 구성 | Epochs | Precision | Recall | mAP50 | mAP50-95 | 메타 JSON | 비고 |
|---|---|---:|---:|---:|---:|---:|---|---|
| `yolov8n_imgsz512` (기준) | 5,200장 (Neg 1,200) | 50 | 0.9912 | 0.9945 | 0.9998 | 0.9863 | - | 검은 배경·유채색 방해물 미포함 |
| `yolov8n_512_ft` | 5,600장 (Neg 1,600) | +20 | 0.9764 | 0.9790 | 0.9960 | 0.9737 | [ft 메타](tables/stage1_ft_model_info.json) | 검은 배경·유채색 추가, 색온도 과증강(`±24`) |
| **`yolov8n_512_ft2`** | **5,600장 (Neg 1,600, intact 2배)** | **+35** | **0.9908** | **0.9876** | **0.9956** | **0.9752** | **[ft2 메타](tables/stage1_ft2_model_info.json)** | **색상 정상화·배경 오탐 감소, AI-G `6 ms` 검증** |

| `yolov8n_512_ft2` 학습 곡선 | `yolov8n_512_ft2` 혼동 행렬 |
|---|---|
| ![yolov8n_512_ft2 학습 곡선](assets/ft2_results.png) | ![yolov8n_512_ft2 혼동 행렬](assets/ft2_confusion_matrix.png) |

![주황색 방해물 무시 및 뒷면 색감 정상화 검증 배치](assets/ft2_val_batch0_pred.jpg)

### 10.3 TOPST AI-G (`EnlightSDK`) NPU 변환 및 실보드 검증
WSL `tc-nn-toolkit` (`Python 3.8 venv`) 환경에서 최종 1단계 모델(`yolov8n_512_ft2`)의 NPU 변환과 실보드 교차 검증을 완료했습니다.

- **변환 파이프라인**: `onnx.utils.extract_model` (`cv3/cv2` 6개 헤드 추출, `--output-order cl`) → `default_box_generator.py` (`43,136 B` `.bin`) → `converter.py` (`8클래스`, `v8`, `dfl-reg-max 16`, `letterbox`) → `quantizer.py` (INT8) → `compiler.py` (`--th-iou 0.45 --th-conf 0.65`) → `aarch64` `net.so` (`3.9 MB`)
- **시뮬레이터(`enlight_sim.py`) 결과**: `10000_F` (`cls 4`, `89.07%`), `10000_B` (`cls 5`, `93.23%`)
- **AI-G 실보드(`tcnnapp`) 결과**: `10000_F` (`0.891`), `10000_B` (`0.826`), 옆의 카드 방해물은 무시하며 NPU 순수 추론 **`6 ms`** 확인

| AI-G 실보드 추론 (`10000_F`, `0.891`, `6 ms`) | AI-G 실보드 추론 (`10000_B`, `0.826`, `6 ms`) |
|---|---|
| ![AI-G 실보드 10000원 앞면 추론 결과](assets/aig_board_10000_F.jpg) | ![AI-G 실보드 10000원 뒷면 추론 결과](assets/aig_board_10000_B.jpg) |

> **AI-G `net.so` 클래스 인덱스 1-based 보정 필수**: `enlight_sim.py`는 `0 ~ 7`로 출력하지만, 컴파일된 AI-G `net.so` (`yolo_detector.c`)는 **0번을 `background`로 비워두고 실제 클래스를 `1 ~ 8` (1-based)** 로 출력합니다(`10000_F` → `5`, `10000_B` → `6`). 따라서 AI-G 보드 런타임 코드에서는 반드시 `cls_id = raw_cls - 1` 로 보정해 `0 ~ 7` 규격과 일치시켜야 합니다.
