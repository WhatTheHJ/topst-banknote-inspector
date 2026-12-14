# Stage 2: 지폐 잔존 면적 비율 추정 · 환불 등급 판정 (TOPST AI-G 호환)

## 파이프라인 개요
1. **1단계 (`stage1_yolo`)**: 이미지에서 지폐 BBox + 권종/면(`1000_F` ~ `50000_B`) 검출
2. **2단계 (`stage2_ratio`)**: 1단계 BBox를 여백 포함 크롭 후 `256x256` 종횡비 유지 레터박스(회색 114 패딩)로 변환하여 **잔존 면적 비율(0.0~1.0)** 및 **환불 등급 보조 확률** 추론
3. **환불 판정 (한국은행 / IF-03 기준)**:
   - `remaining_ratio >= 0.75` → **전액 환불 (`full`, 100%)**
   - `0.40 <= remaining_ratio < 0.75` → **반액 환불 (`half`, 50%)**
   - `remaining_ratio < 0.40` → **무효 (`void`, 0%)**

## 실행 방법

### 1) 2단계 본 학습 (`train/` 에서 실행)
```powershell
cd train
python stage2_ratio/train.py
```
- 기본 설정: [config.yaml](file:///c:/Users/kccistc/Desktop/topst-banknote-inspector/train/stage2_ratio/config.yaml) (`resnet18`, `img_size=256`, `epochs=40`, `batch_size=32`, 데이터 `data/processed/damaged`)
- 결과물: `runs/stage2_ratio/resnet18_ratio_v1/{weights/best.pt, results.png, history.csv, model_info.json}`

### 2) TOPST AI-G용 ONNX 내보내기
```powershell
cd train
python stage2_ratio/export_aig.py --weights runs/stage2_ratio/resnet18_ratio_v1/weights/best.pt
```
- 정적 FP32 ONNX `(1, 3, 256, 256) -> (1, 4)` (`[remaining_ratio, logit_void, logit_half, logit_full]`) 생성 및 `onnxruntime` 수치 일치 검증
- `exports/aig_stage2_v1/` 에 `calib_images/`, `model_info.json`, `enlight_convert_cmd.sh` 생성

### 3) 1단계 + 2단계 통합 추론 확인
```powershell
cd train
python pipeline_infer.py --source data/processed/damaged/images/test --balanced --max-images 16
```
- 미학습/평가 이미지 확인:
```powershell
python pipeline_infer.py --source data/processed/damaged/images/test --balanced --max-images 16 --out-dir runs/e2e_unseen
```
