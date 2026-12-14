# 최적화 연구 실험 가이드 (`train/experiments/`)

이 폴더에는 모델 경량화, 양자화, 지식 증류, 실물 배경 합성 효과를 정량 비교하기 위한 실험 스크립트 4종이 정리되어 있습니다.

## 1. 실험 1 — 입력 해상도 최적화 (`416 / 512 / 640`)
```powershell
cd train
python experiments/exp1_imgsz_benchmark.py
```
- 출력: `runs/experiments/exp1_imgsz/{exp1_report.md, exp1_charts.png, exp1_results.csv}`

## 2. 실험 2 — 2단계 경량 백본 · 해상도 비교 (`ResNet18` vs `MobileNetV2`)
```powershell
cd train
python experiments/exp2_stage2_backbones.py
```
- 출력: `runs/experiments/exp2_stage2_backbones/{exp2_report.md, exp2_charts.png, exp2_results.csv}`

## 3. 실험 3 — FP32 vs INT8 정적 양자화(PTQ) 비교
```powershell
cd train
python experiments/exp3_quantization_eval.py
```
- 이미 학습된 1단계 `yolov8n` 및 2단계 `resnet18` 가중치를 이용해 **FP32 PyTorch / FP32 ONNX / INT8(무작위 보정 50장) / INT8(균형 보정 150장)** 의 크기·CPU 속도·정확도·오탐률을 비교합니다.
- 출력: `runs/experiments/exp3_quantization/{exp3_report.md, exp3_charts.png, exp3_results.csv}`

## 4. 실험 4 — 지식 증류 (`YOLOv8m` Teacher → `YOLOv8n` Student)
```powershell
cd train
python experiments/exp4_distill_yolov8.py
```
- Teacher(`yolov8m`)의 P3/P4/P5 Spatial Attention Map 및 Detect 분류 로짓을 Student(`yolov8n`)로 증류해 경량 모델의 정밀도를 끌어올립니다.
- 출력: `runs/experiments/exp4_distill/{exp4_report.md, exp4_charts.png, exp4_results.json}`

## 5. 실물 배경 추출 및 합성 반영
```powershell
cd train/preprocess
python extract_real_backgrounds.py --max-images 200
```
- 추출 완료 후 `train/data/backgrounds/` 에 배경 이미지가 저장되며, `train/preprocess/configs/damage.yaml` 의 `scene.backgrounds_dir: data/backgrounds` 설정으로 `damage_generator run --overwrite` 를 실행하면 실물 배경이 섞인 데이터셋이 생성됩니다.
