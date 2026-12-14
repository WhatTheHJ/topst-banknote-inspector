# train/preprocess/ — 데이터 전처리 · 합성

스크립트만 올린다. 사진·데이터셋은 Git에 올리지 않고 공유 드라이브 위치만 여기 적는다.
실물 지폐는 촬영만 하고, 출력·복사해서 시험용으로 만들지 않는다. 평가셋과 학습 데이터는 섞지 않는다.

## 데이터 위치

데이터는 `train/data/` 에 둔다 (Git 제외). 설정 파일의 상대 경로는 `train/` 기준이다.

```
train/data/
├── raw/          원본 데이터셋 zip
├── processed/    normalized/ (정규화 결과), damaged/ (손상 합성 결과), review/ (검수 시트)
├── references/   방향 정렬용 기준 템플릿 ({권종}_{F|B}.png)
└── backgrounds/  손상 합성용 배경 사진 (판정대 배경을 촬영해 넣는다. 비어 있으면 절차적 배경만 사용)
```

## 실행

`train/preprocess/` 에서 실행한다.

```
pip install -r requirements.txt
python -m banknote_normalizer run
python extract_real_backgrounds.py --max-images 200                   # 선택: 실물 배경 → data/backgrounds/
python -m damage_generator run [--fraction 0.01] [--overwrite]   # 손상 합성 (설정: configs/damage.yaml)
python -m damage_generator preview [--split train]               # 검수 시트 → processed/review/
python -m pytest tests
```

## 손상 합성 (damage_generator)

- 목표 잔존 면적비를 먼저 뽑고(판정 경계 40%·75% 근처를 더 많이), 손상 모양을 그 값에 맞춘다.
- 손상 유형: 부패(decay), 탐(burn), 모서리 손실(corner), 찢김(tear), 자름(cut). 비중은 한국은행 손상 원인(부패 49%, 화재 34%)을 따른다.
  라벨 `damage_type` 은 IF-03 값 tear/burn/none (부패는 tear 로 묶음), 세부는 `damage_subtype`.
- 노화 효과(변색, 물 얼룩, 곰팡이 점, 구김, 가장자리 갈변)는 면적을 바꾸지 않는다. 손상 없는 지폐에 입혀 오인 유발 샘플(`intact_aged`)을 만든다.
- 손상 없음 약 25% = 합성 + 실제 촬영 사진(`real_intact`, 원본 zip 에서 다시 읽음). test 는 판정(full/half/void)을 1/3씩 맞춘다.
- 탄화 띠는 남은 면적에 포함한다 (떨어져 나간 부분만 제거).
- split 은 원본 사진 단위로 나눠서 같은 원본의 변형이 train/val/test 에 섞이지 않는다.
- 비지폐 사각형 하드 네거티브(`negatives.ratio`)와 지폐 주변 방해물(`distractor_prob`)을 함께 합성해 1단계 오탐을 줄인다 (`neg_*` 샘플은 0바이트 빈 YOLO 라벨).
- 출력: `images/{split}/*.jpg` (640x480 장면), `masks/{split}/*.png` (남은 지폐 영역), `labels/{split}/*.txt` (YOLO Detect 라벨), `labels/{split}.jsonl`, `dataset.yaml`, `summary.json`.
  면적비 정답(`area_ratio`)은 템플릿 좌표계에서 계산한 값이다.
