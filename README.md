# Show Me The Money — 훼손 화폐 비전 인식 및 교환 판정 시스템

카메라 아래에 지폐를 놓으면 **1초 이내에 권종(8클래스), 잔존 면적 비율, 교환 판정(전액/반액/무효), 환불 금액**을 자동 산출하는 TOPST 기반 엣지 AI 비전 시스템입니다.

---

## 1. 프로젝트 개요

### 배경
- 훼손된 지폐는 남은 면적 비율에 따라 교환 금액이 결정되지만, 기존에는 사람이 가늠자로 직접 측정해 정밀도 한계와 판정 분쟁의 소지가 있었습니다.
- 본 프로젝트는 Raspberry Pi 5 카메라 스트리밍, TOPST AI-G(NPU 1단계 검출), TOPST D3-G(MQTT 브로커 · CPU 2단계 잔존율 추론 · DB 저장 · 웹 대시보드)를 연동해 훼손 화폐 판정을 자동화합니다.

### 한국은행 교환 판정 기준
| 남은 면적 비율 | 판정 (`refund_grade`) | 환불 금액 |
|---|---|---|
| 원래 크기의 3/4 이상 (`75%` 이상) | 전액 (`full`) | 액면 전액 |
| 2/5 이상 3/4 미만 (`40%` 이상 `75%` 미만) | 반액 (`half`) | 액면의 절반 |
| 2/5 미만 (`40%` 미만) | 무효 (`void`) | `0원` |
| 권종 미판별 | 판정 불가 (`unknown`) | `0원` |

### 권종별 기준 크기 (면적비 계산용)
| 권종 | 기준 크기 (mm) | 고정 클래스 (`cls_id`: `0 ~ 7`) |
|---|---|---|
| 1천원권 | `136 × 68` | `0: 1000_F`, `1: 1000_B` |
| 5천원권 | `142 × 68` | `2: 5000_F`, `3: 5000_B` |
| 1만원권 | `148 × 68` | `4: 10000_F`, `5: 10000_B` |
| 5만원권 | `154 × 68` | `6: 50000_F`, `7: 50000_B` |

---

## 2. 시스템 아키텍처

```mermaid
flowchart LR
    Train["학습 PC (train/)"]
    Cam["USB 웹캠 x2 (PLEOMAX 300K)"]
    Pi["Raspberry Pi 5 x2 (pi/stream.py)"]
    AIG["TOPST AI-G (C++17 / NPU YOLOv8n INT8)"]

    subgraph D3G["TOPST D3-G"]
        Broker["Mosquitto Broker (:1883)"]
        Hub["D3 Hub + Stage 2 CPU (MobileNetV2 ONNX)"]
        DB[("SQLite (smtm.db) + snap/*.jpg")]
        Web["Web Dashboard (HTTP :8000)"]
    end

    Cam --> Pi
    Pi -- "TCP :5000 MNDT 640x480 15FPS JPEG (IF-01)" --> AIG
    Train -. "SSH: NPU 모델 배포 (IF-06)" .-> AIG
    Train -. "SSH: Stage 2 ONNX 배포" .-> Hub
    AIG -- "MQTT :1883 smtm/{cam}/event, frame, status (IF-03, IF-05)" --> Broker
    Broker --> Hub
    Hub --> DB
    Hub -- "MQTT smtm/gw/result (IF-04)" --> Broker
    Broker <-- "MQTT frame, status / aig/cmd" --> Web
    DB <-- "판정 이력 조회 · 삭제" --> Web
```

### 장치별 역할
| 장치 | 역할 | 주요 구현 |
|---|---|---|
| **Raspberry Pi 5 (×2)** | USB 웹캠(`640×480`, `15 FPS`) 또는 평가 이미지 TCP 송출 | `pi/stream.py` |
| **TOPST AI-G** | TCP 수신(카메라별 최신 1슬롯), NPU 1단계 권종·위치 추론, `need=3`/`miss=5` 기반 `enter`/`leave` 상태 머신 및 MQTT 발행 | `aig/cpp/` (운영), `aig/*.py` (PC/ONNX/Mock 테스트) |
| **TOPST D3-G** | Mosquitto 브로커, 2단계 잔존율 추론(ONNX CPU), SQLite·스냅샷 저장, 웹 대시보드 제공 | `d3/hub/`, `d3/web/`, `d3/mosquitto.conf` |
| **학습용 PC** | 정상 지폐 투시 보정·정렬, 훼손 지폐/네거티브 합성, 1·2단계 학습 및 ONNX/NPU 변환 | `train/preprocess/`, `train/stage1_yolo/`, `train/stage2_ratio/` |

---

## 3. 웹 대시보드 (`d3/web/`)

> **[대시보드 스크린샷 삽입 공간]**
> 실제 대시보드 캡처 이미지를 추가한 뒤 아래 주석을 해제해 연결하세요. (권장 경로: `docs/assets/dashboard.png`)
>
> <!-- ![Web Dashboard Preview](docs/assets/dashboard.png) -->

| 항목 | 설명 |
|---|---|
| **화면 예시 위치** | `docs/assets/dashboard.png` *(추후 실제 대시보드 이미지 삽입 예정)* |
| **접속 주소** | `http://<D3_IP>:8000/` (기본 브로커/웹 서버: `10.10.16.101:8000`) |

### 주요 기능
- **실시간 모니터링**: MQTT `frame`·`status` 구독을 통한 카메라 실시간 영상, AI-G 온라인 상태·추론 시간·온도 표시
- **판정 이력 및 누적 집계**: 은행(`web/static/config.js`), 권종, 판정 등급(`full`/`half`/`void`/`error`) 필터링 및 `더 보기` 조회(20건씩 최대 500건), 전체 누적 환불 금액 집계
- **판정 삭제**: `SMTM_WEB_PASSWORD` 인증 후 짝이 되는 `leave` 기록과 스냅샷 이미지(`snap/{id}.jpg`) 일괄 삭제 (`wait` 상태 제외)
- **원격 신뢰도 설정**: 상단 `신뢰도 설정` UI에서 AI-G 1단계 검출 신뢰도 기준값(`0.01 ~ 0.99`)을 전체 또는 카메라별로 실시간 변경(`{team}/aig/cmd` 발행)

---

## 4. AI 추론 파이프라인 및 모델 성능

본 시스템은 경량화 및 경계 정밀도(`40%` / `75%`) 확보를 위해 **NPU 1단계 검출 + CPU 2단계 잔존율 회귀**로 역할을 분리했습니다.

| 단계 | 실행 장치 | 선정 모델 | 입력 규격 | 주요 검증 성능 |
|---|---|---|---|---|
| **Stage 1 (권종 · 위치 검출)** | TOPST AI-G (NPU) | `yolov8n_512_ft2` (INT8 양자화) | `512×512` RGB Letterbox | Test `Precision 0.9908` · `Recall 0.9876` · `mAP50 0.9956` · `mAP50-95 0.9752`, **AI-G NPU ~6ms 검증** |
| **Stage 2 (잔존율 · 등급 판정)** | TOPST D3-G (CPU) | `mobilenet_v2:256` (FP32 ONNX, `8.7MB`) | `256×256` 크롭·레터박스 | Test `MAE 0.0375` · `Grade Acc 87.2%` · CPU `13.14ms` |

- **초경량 조합**: 1단계 INT8(`~3.41MB`) + 2단계 ONNX(`8.7MB`) 합산 약 **`~12.1MB`**
- 상세한 백본·해상도·양자화·지식 증류 비교 실험 결과는 [train/research_report/research_report.md](train/research_report/research_report.md) 에서 확인할 수 있습니다.

---

## 5. 주요 인터페이스 요약 (ICD v1.0)

세부 필드 규격과 SQLite `events` 스키마는 [docs/project.md](docs/project.md) 를 따릅니다.

| ID | 구간 | 프로토콜 / 경로 | 내용 |
|---|---|---|---|
| **IF-01** | Pi → AI-G | TCP `5000` (`MNDT` 바이너리 패킷) | `640×480` JPEG + JSON 헤더(`cam`, `seq`, `ts`, `sample_name`), `15 FPS` 송출 |
| **IF-03** | AI-G → D3-G | MQTT `smtm/{cam}/event` (QoS 1) | 지폐 `enter` / `leave` 이벤트 JSON (원본 JPEG Base64, `box`, `conf`, `infer_ms`, `dwell`) |
| **IF-04** | D3-G → 구독자 | MQTT `smtm/gw/result` (QoS 1) | 2단계 판정 결과 (`face_value`, `remaining_ratio`, `refund_grade`, `refund_amount`, `stage2_ms`) |
| **IF-05** | AI-G → D3-G | MQTT `smtm/aig/status` (QoS 1, Retain + LWT) | 5초 주기 장치 상태(온라인 여부, 모델 버전, 추론 시간, 온도, 카메라 연결 상태) |
| **IF-06** | 학습 PC → AI-G | SSH 파일 배포 | NPU 모델 폴더, 입력 크기, 8클래스 순서, 모델 버전 |
| **IF-07** | 평가셋 → Pi/AI-G | 파일 | 평가셋 이미지 + 정답표 CSV (`source` 기반 대조) |

---

## 6. 저장소 구조

```text
topst-banknote-inspector/
├── README.md                  # 프로젝트 전체 개요 및 가이드 (본 문서)
├── docs/
│   └── project.md             # 팀 공통 기준 (판정 기준, IF-01~07, SQLite 스키마)
├── pi/                        # Raspberry Pi 5 영상/평가셋 송출 (TCP MNDT)
│   ├── README.md
│   ├── requirements.txt
│   └── stream.py
├── aig/                       # TOPST AI-G 1단계 NPU 추론 서버 (C++17 & Python)
│   ├── README.md
│   ├── config.example.json
│   ├── cpp/                   # Yocto AI-G 보드 운영용 C++17 네이티브 서버
│   ├── tests/                 # 단위 및 E2E 통합 테스트
│   └── *.py                   # PC/ONNX/Mock 검증용 Python 서버 및 시뮬레이터
├── d3/                        # TOPST D3-G 브로커 · 허브 · 2단계 추론 · 웹 대시보드
│   ├── README.md
│   ├── hub/                   # MQTT 수신, SQLite 저장, Stage 2 ONNX 추론
│   ├── web/                   # HTTP 대시보드 (:8000)
│   ├── tests/                 # 허브, 2단계 추론, 대시보드 단위 테스트
│   ├── schema.sql             # SQLite 테이블 정의 (events)
│   ├── mosquitto.conf
│   └── smtm-hub.service
└── train/                     # 전처리, 손상 합성, 1·2단계 학습, 실험, 리포트
    ├── README.md
    ├── data/                  # 데이터 저장 경로 (.gitkeep만 Git 추적)
    ├── preprocess/            # 정상 지폐 투시 보정 및 훼손/네거티브 합성
    ├── stage1_yolo/           # 1단계 YOLO 학습 · 벤치마크 · AI-G ONNX 내보내기
    ├── stage2_ratio/          # 2단계 잔존율 회귀 학습 · ONNX 내보내기
    ├── experiments/           # 해상도/백본/INT8 양자화/지식 증류 비교 실험
    └── research_report/       # 실험 종합 보고서, 시각화 차트, 수치 표
```

---

## 7. 빠른 시작 (Quick Start)

### 1) TOPST D3-G (브로커 · 허브 · 대시보드)
```bash
# 보드 패키지 및 의존성 설치 (d3/README.md 참고)
sudo apt install -y mosquitto python3-paho-mqtt sqlite3 python3-opencv python3-pip
python3 -m pip install --user onnxruntime "numpy<2"

# Mosquitto 및 허브 서비스 실행
sudo cp d3/mosquitto.conf /etc/mosquitto/conf.d/smtm.conf && sudo systemctl restart mosquitto
sudo cp d3/smtm-hub.service /etc/systemd/system/ && sudo systemctl enable --now smtm-hub

# 웹 대시보드 실행 (d3/ 디렉터리 기준)
cd d3
SMTM_WEB_PASSWORD='설정한_비밀번호' python3 -m web
```

### 2) TOPST AI-G (1단계 NPU 추론 서버)
- **AI-G 보드 운영 (C++17 크로스 빌드, WSL Ubuntu-22.04)**
  ```bash
  cd aig/cpp
  make fetch-stb
  make
  # 생성된 build/aig_server_aarch64 와 aig/config.example.json 을 보드로 복사 후 실행
  ```
- **PC 단독 검증 (Python Mock / ONNX)**
  ```bash
  pip install -r aig/requirements.txt
  python -m aig.aig_server --config aig/config.example.json --backend mock
  python -m aig.mock_pi_sender --host 127.0.0.1 --port 5000 --cams cam1 cam2 --fps 15
  ```

### 3) Raspberry Pi 5 (영상 송출)
```bash
cd pi
pip install -r requirements.txt
python3 stream.py --camera 0            # USB 카메라 송출
python3 stream.py --photos photos       # 평가 사진 반복 송출
```

### 4) 단위 테스트 실행
```bash
# AI-G 테스트 (저장소 루트)
python -m unittest discover -s aig/tests -v

# D3-G 테스트 (d3/ 디렉터리)
cd d3 && python3 -m unittest discover tests

# 전처리 · 손상 합성 테스트 (train/preprocess/ 디렉터리)
cd train/preprocess && python -m pytest tests -v

# 2단계 회귀 테스트 (train/ 디렉터리)
cd train && python stage2_ratio/test_stage2.py
```

---

## 8. Git 협업 규칙 및 주의사항

- **Git 업로드 금지**: 데이터셋, 모델 가중치/바이너리(`.pt`, `.onnx`, `.enlight`, `.so`), DB 파일(`.db`), 비밀번호는 Git에 올리지 않습니다.

### 브랜치 전략
| 브랜치 | 용도 |
|---|---|
| `main` | 보호됨. 직접 push 금지 |
| `develop` | 개발 통합 브랜치. PR로만 합침 |
| 개인 브랜치 | 각자 작업용. `develop`에서 분기 |

### 작업 순서
```bash
git checkout develop && git pull            # 1. 최신 develop 받기
git checkout -b <개인 브랜치>                # 2. 개인 브랜치 생성
git add <파일> && git commit -m "feat: ..."  # 3. 작업 후 커밋
git push -u origin <개인 브랜치>             # 4. 원격 푸시
```
5. GitHub에서 **개인 브랜치 → `develop`** 으로 Pull Request를 생성합니다.

### 커밋 메시지 규칙
| 종류 | 형식 | 예시 |
|---|---|---|
| 새 기능 | `feat: 내용` | `feat: D3 허브 중복 note_id 무시` |
| 수정 | `fix: 내용` | `fix: 스트림 재연결 간격 수정` |
| 문서 | `docs: 내용` | `docs: 루트 README 아키텍처 및 가이드 정리` |
