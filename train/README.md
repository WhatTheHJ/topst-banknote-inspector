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

## 2. 폴더 구성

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
└── experiments/                       # 해상도(exp1), 경량 백본(exp2), INT8 양자화(exp3), 지식 증류(exp4) 실험
```

- 각 모듈의 세부 실행 옵션은 [preprocess/README.md](preprocess/README.md), [stage1_yolo/README.md](stage1_yolo/README.md), [stage2_ratio/README.md](stage2_ratio/README.md), [experiments/README.md](experiments/README.md) 를 참고한다.

---

## 3. 경로 및 개발 주의 규칙

1. **상대 경로 기준**: 모든 설정 파일과 스크립트의 상대 경로는 `train/` 기준(`data/processed/...`, `data/backgrounds/`)으로 해석한다.
2. **좌우/상하 반전 증강 금지**: 1·2단계 모두 `fliplr: 0.0`, `flipud: 0.0` 유지 (문자·초상 반전으로 인한 오분류 방지).
3. **Windows 한글/공백 경로 보호**: OpenCV 파일 입출력 시 `cv2.imread`/`cv2.imwrite` 대신 `np.fromfile` + `cv2.imdecode`, `cv2.imencode` + `Path.write_bytes` 를 사용한다.
4. **Ultralytics 설정 경로 고정**: `import ultralytics` 전에 `YOLO_CONFIG_DIR` 을 `train/.ultralytics` 로 고정한다.
5. **2단계 네거티브 필터링**: `labels/{split}.jsonl` 에는 하드 네거티브(`is_negative: true`, `verdict: "none"`)가 포함되므로 2단계 로더(`stage2_ratio/dataset.py`)에서 이를 제외한다.

---

## 4. 빠른 실행 명령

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
