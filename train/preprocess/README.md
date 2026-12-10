# train/preprocess/ — 데이터 전처리 · 합성

스크립트만 올린다. 사진·데이터셋은 Git에 올리지 않고 공유 드라이브 위치만 여기 적는다.
실물 지폐는 촬영만 하고, 출력·복사해서 시험용으로 만들지 않는다. 평가셋과 학습 데이터는 섞지 않는다.

## 데이터 위치

데이터는 `train/data/` 에 둔다 (Git 제외). 설정 파일의 상대 경로는 `train/` 기준이다.

```
train/data/
├── raw/          원본 데이터셋 zip
├── processed/    normalized/ (정규화 결과), review/ (검수 시트)
└── references/   방향 정렬용 기준 템플릿 ({권종}_{F|B}.png)
```

## 실행

`train/preprocess/` 에서 실행한다.

```
pip install -r requirements.txt
python -m banknote_normalizer run
python -m pytest tests
```
