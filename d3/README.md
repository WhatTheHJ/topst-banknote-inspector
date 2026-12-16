# d3/ — D3-G 브로커 · 수신 · DB

- `hub/` 수신 프로그램 (MQTT → 사진 + SQLite), `schema.sql` DB 테이블 `events`
- `web/` 대시보드 (DB는 읽기만 함, 화면과 상태는 MQTT `frame`·`status` 구독). 은행 이름은 `web/static/config.js`
- `tests/` 허브 저장·대시보드 조회 시험 (브로커 없이 실행)
- `mosquitto.conf` 브로커 설정, `smtm-hub.service` 자동 실행

현재는 사건과 사진 저장까지 한다. 2단계 추론(잔존율·환불등급)은 아직 없어서 `refund_grade`가 `wait`로 남는다.

## 환경 변수
| 이름 | 기본값 | 내용 |
|---|---|---|
| `SMTM_TEAM` | `smtm` | 토픽 접두어. AI-G와 같아야 한다. 대시보드 기본값은 현재 AI-G가 쓰는 `team01` |
| `SMTM_BROKER` | `127.0.0.1` | 브로커 주소 |
| `SMTM_DB` | `~/smtm/data/smtm.db` | DB 파일. 사진은 같은 폴더의 `snap/{id}.jpg`. 대시보드 기본값은 `/home/topst/smtm/data/smtm.db` |
| `SMTM_WEB_PORT` | `8000` | 대시보드 포트 |

## 대시보드 실행
```bash
python3 -m web    # http://10.10.16.101:8000/
```

## 보드 설치
```bash
sudo apt install -y mosquitto python3-paho-mqtt sqlite3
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
