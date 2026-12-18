# d3/ — D3-G 브로커 · 수신 · DB

- `hub/` 수신·저장(MQTT → 사진 + SQLite)과 2단계 추론(`stage2.py`), `schema.sql` DB 테이블 `events`
- `web/` 대시보드 (DB는 판정을 삭제할 때만 씀, 화면과 상태는 MQTT `frame`·`status` 구독, AI-G 신뢰도 기준 변경은 `{team}/aig/cmd` 발행). 은행 이름은 `web/static/config.js`
- `tests/` 허브 저장·2단계 추론·대시보드 조회 시험 (브로커 없이 실행)
- `mosquitto.conf` 브로커 설정, `smtm-hub.service` 자동 실행

`enter`를 저장하면 `refund_grade`가 `wait`이고, 2단계 추론이 끝나면 `full` / `half` / `void`(실패하면 `error`)로 바뀐다.
모델이나 추론 라이브러리가 없으면 저장만 하고 `wait`로 남긴다. 준비한 뒤 허브를 다시 켜면 남은 `wait`부터 처리한다.

## 환경 변수
| 이름 | 기본값 | 내용 |
|---|---|---|
| `SMTM_TEAM` | `smtm` | 토픽 접두어. AI-G와 같아야 한다 |
| `SMTM_BROKER` | `127.0.0.1` | 브로커 주소 |
| `SMTM_DB` | `~/smtm/data/smtm.db` | DB 파일. 사진은 같은 폴더의 `snap/{id}.jpg`(대시보드는 `{id}_*.jpg`도 찾음). 대시보드 기본값은 `/home/topst/smtm/data/smtm.db` |
| `SMTM_STAGE2_MODEL` | `~/smtm/models/mobilenet_v2_256.onnx` | 2단계 모델 (FP32 ONNX). Git에 올리지 않는다 |
| `SMTM_WEB_PORT` | `8000` | 대시보드 포트 |
| `SMTM_WEB_PASSWORD` | (없음) | 판정 삭제 비밀번호. 없으면 삭제할 수 없다. Git에 올리지 않는다 |

## 대시보드 실행
```bash
python3 -m web    # http://10.10.16.101:8000/
SMTM_WEB_PASSWORD='정한 비밀번호' python3 -m web    # 삭제까지 쓸 때
```
판정 이력은 은행·권종·판정으로 거를 수 있고, `더 보기`로 20건씩 최대 500건까지 본다. 누적 금액에는 필터를 적용하지 않는다.
상단 `신뢰도 설정` 버튼으로 AI-G 1단계 검출 신뢰도(confidence) 기준값(`0.01~0.99`)을 전체 또는 카메라별로 변경(`{team}/aig/cmd` 발행)할 수 있다.

판정을 삭제하면 짝이 되는 `leave`와 사진도 지우며 되돌릴 수 없다. `wait`인 판정은 지우지 않는다.
DB와 `snap/` 폴더에 쓸 수 있는 계정(허브와 같은 `topst`)으로 실행한다.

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
