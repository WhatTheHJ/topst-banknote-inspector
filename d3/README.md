# d3/ — D3-G 브로커 · 수신 · DB

- `hub/` 수신·저장(MQTT → 사진 + SQLite)과 2단계 추론(`stage2.py`), `schema.sql` DB 테이블 `events`
- `tests/` 허브 저장 시험 (브로커 없이 실행)
- `mosquitto.conf` 브로커 설정, `smtm-hub.service` 자동 실행

`enter`를 저장하면 `refund_grade`가 `wait`이고, 2단계 추론이 끝나면 `full` / `half` / `void`(실패하면 `error`)로 바뀐다.
모델이나 추론 라이브러리가 없으면 저장만 하고 `wait`로 남긴다. 준비한 뒤 허브를 다시 켜면 남은 `wait`부터 처리한다.

## 환경 변수
| 이름 | 기본값 | 내용 |
|---|---|---|
| `SMTM_TEAM` | `smtm` | 토픽 접두어. AI-G와 같아야 한다 |
| `SMTM_BROKER` | `127.0.0.1` | 브로커 주소 |
| `SMTM_DB` | `~/smtm/data/smtm.db` | DB 파일. 사진은 같은 폴더의 `snap/{id}.jpg` |
| `SMTM_STAGE2_MODEL` | `~/smtm/models/mobilenet_v2_256.onnx` | 2단계 모델 (FP32 ONNX). Git에 올리지 않는다 |

## 보드 설치
```bash
sudo apt install -y mosquitto python3-paho-mqtt sqlite3 python3-opencv python3-pip
# numpy 2는 apt의 OpenCV와 맞지 않는다. 허브를 실행하는 topst 계정으로 설치한다
python3 -m pip install --user onnxruntime "numpy<2"
sudo cp mosquitto.conf /etc/mosquitto/conf.d/smtm.conf && sudo systemctl restart mosquitto
sudo cp smtm-hub.service /etc/systemd/system/ && sudo systemctl enable --now smtm-hub
journalctl -u smtm-hub -f
```

## 시험
```bash
python3 -m unittest discover tests
```

## 조회할 때 주의
`enter`와 `leave`가 각각 한 줄이다. 지폐 수와 환불액은 `kind = 'enter'`로 걸러서 집계한다.
