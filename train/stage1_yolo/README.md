# Stage 1: YOLOv8 지폐 검출 · 권종/면 분류 (TOPST AI-G 호환)

## 왜 YOLOv8 Detect 인가?
- TOPST AI-G의 Telechips EnlightSDK(`converter.py`, `tcnnapp`)는 `--type obj --yolo-version v8 --dfl-reg-max 16` 기반 **YOLOv8 Detection**을 기본 지원합니다.
- `YOLOv8-seg`의 ProtoNet 마스크 헤드는 기본 NPU 후처리 파이프라인과 호환되지 않으므로, **1단계는 YOLOv8 Detect로 지폐 영역 + 권종/면(8클래스)을 검출**하고, 이후 2단계(크롭 이미지 기반 잔존 면적/환불 판정)로 확장하는 구조입니다.

## 클래스 순서 (IF-06)
| ID | 클래스 |
|---|---|
| 0 | `1000_F` |
| 1 | `1000_B` |
| 2 | `5000_F` |
| 3 | `5000_B` |
| 4 | `10000_F` |
| 5 | `10000_B` |
| 6 | `50000_F` |
| 7 | `50000_B` |

## 실행 순서

### 1) 손상 합성 데이터 생성 (`train/preprocess/` 에서 실행)
```powershell
cd train/preprocess
python -m damage_generator run --overwrite
```
- 출력 위치: `train/data/processed/damaged/` (`images/`, `labels/{split}/*.txt`, `labels/{split}.jsonl`, `masks/`, `dataset.yaml`, `summary.json`)
- 샘플 검수 시트: `train/data/processed/review/damage_preview_train.png`

### 2) 1단계 YOLOv8 학습 (`train/` 에서 실행)
```powershell
cd train
python stage1_yolo/train.py
```
- 기본 설정: [config.yaml](file:///c:/Users/kccistc/Desktop/topst-banknote-inspector/train/stage1_yolo/config.yaml) (`yolov8n.pt`, `imgsz=640`, `epochs=50`, `fliplr=0.0`, `flipud=0.0`)
- 더 높은 정확도가 필요하면 `--model yolov8s.pt` 옵션을 사용하세요.

### 3) TOPST AI-G용 ONNX 내보내기
> 최초 1회 ONNX 패키지가 필요하면 `pip install onnx onnxslim onnxruntime` 설치 후 실행합니다.
```powershell
cd train
python stage1_yolo/export_aig.py --weights runs/stage1_yolo/yolov8n_banknote_v1/weights/best.pt
```
- 출력 위치: `train/exports/aig_v1/`
  - 정적 FP32 ONNX (`imgsz=640`, `opset=12`, `dynamic=False`)
  - `calib_images/` (양자화 보정용 대표 이미지)
  - `model_info.json` (IF-06 전달용 메타정보)
  - `enlight_convert_cmd.sh` (EnlightSDK `converter.py` 실행 명령 템플릿)

### 4) 연구용 YOLO 버전별 비교 벤치마크 (`train/` 에서 실행)
```powershell
cd train
python stage1_yolo/benchmark.py
```
- 기본 비교 모델: `yolov5nu.pt`, `yolov5su.pt`, `yolov5mu.pt`, `yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`
- 출력 위치: `runs/stage1_benchmark/` (`benchmark_report.md`, `benchmark_charts.png`, `benchmark_results.csv`, `benchmark_results.json`)
- 테스트셋 `mAP50`/`mAP50-95`, 추론 속도(ms/FPS), 파라미터 수/GFLOPs, **하드 네거티브 오탐률(Neg FP Rate)** 을 한 번에 비교합니다.
