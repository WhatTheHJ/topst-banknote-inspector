# d3/ — D3-G 브로커 · 수신 · DB

- `hub/` 수신 프로그램 (MQTT → SQLite), `schema.sql` DB 테이블
- `mosquitto.conf` 브로커 설정, `smtm-hub.service` 자동 실행

## 보드 설치
```bash
sudo apt install -y mosquitto python3-paho-mqtt sqlite3
sudo cp mosquitto.conf /etc/mosquitto/conf.d/smtm.conf && sudo systemctl restart mosquitto
sudo cp smtm-hub.service /etc/systemd/system/ && sudo systemctl enable --now smtm-hub
journalctl -u smtm-hub -f
```
