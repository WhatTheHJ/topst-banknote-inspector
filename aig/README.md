# aig/ — AI-G 1단계 NPU 상주 추론 서버 (ICD v1.0)

`AIG_D3_INTERFACE_SPEC.md` (`schema_version: "1.0"`) 기반 **TOPST AI-G** 직송 구조 서버 구현입니다.

```
[Pi 5 cam1, cam2] --(TCP :5000, MNDT Binary JPEG)--> [AI-G aig_server.py] --(MQTT :1883)--> [D3-G]
```

## 1. 구성 옵션

1. **AI-G 보드 운영용 C++17 네이티브 바이너리 (`aig/cpp/`)**: `python3`가 없는 Yocto AI-G 보드(`/usr/lib/libtcndnpu.so.1` + `/opt/mqtt/libmosquitto.so.1`)용
2. **PC / ONNX / Mock 테스트용 Python 서버 (`aig/*.py`)**: PC 단독 검증 및 단위 테스트용

| 파일 | 역할 |
|---|---|
| `cpp/` | AI-G 보드용 C++17 네이티브 서버 (`libtcndnpu.so.1` + `libmosquitto.so.1` 동적 로드) |
| `config.example.json` | 팀 공통 설정 템플릿 (`schema_version: "1.0"`, IP/포트/모델/임계값) |
| `config.py` | 설정 로더 및 고정 8클래스(`1000_F`..`50000_B`) / 액면가 상수 |
| `preprocess.py` | `512×512` RGB Letterbox 전처리, Section 5.3 Un-letterbox 역변환, `480×360` Q60 오버레이 렌더링 |
| `inference.py` | Stage 1 추론 백엔드 (`NpuStage1Engine`, `OnnxStage1Engine`, `MockStage1Engine`) |
| `stream_server.py` | Port `5000` TCP 바이너리 수신 서버 (`!4sI` + JSON + JPEG, 카메라별 **1-슬롯 최신 프레임 덮어쓰기**) |
| `state_machine.py` | 카메라별 `need=3` / `miss=5` `enter`/`leave` 상태 머신 (Clean 원본 JPEG Base64 유지) |
| `mqtt_client.py` | `paho-mqtt` 1.x/2.x 호환 클라이언트 (LWT, `1~5s` 재연결, `{team}/aig/cmd` 구독) |
| `aig_server.py` | 상주 서버 메인 (추론 워커, `3.0s` 카메라 단절 감지, `5.0s` 하트비트, `<=10 FPS` 프레임 스로틀) |
| `mock_pi_sender.py` | 단독 검증용 Pi 5 TCP 송신 시뮬레이터 |
| `smtm-aig.service` | Python 버전 `systemd` 서비스 파일 |
| `tests/test_aig.py` | 단위 및 E2E 통합 테스트 |

## 2. AI-G 보드 C++17 크로스 컴파일 & 배포 (`aig/cpp/`)

### WSL Ubuntu-22.04에서 빌드
```bash
cd aig/cpp
make fetch-stb   # stb_image.h / stb_image_write.h 다운로드 (최초 1회)
make             # build/aig_server_aarch64 생성 (aarch64-linux-gnu-g++)
make host        # (선택) 로컬 x86_64 테스트용 build/aig_server_host 생성
```

### AI-G 보드로 복사 및 실행
```bash
scp aig/cpp/build/aig_server_aarch64 root@10.10.16.131:/home/root/aig_server
scp aig/config.example.json root@10.10.16.131:/home/root/config.json

# AI-G 보드에서 실행
ssh root@10.10.16.131
chmod +x /home/root/aig_server
/home/root/aig_server --config /home/root/config.json
# NPU 모델 없이 MQTT/스트림만 테스트할 때:
# /home/root/aig_server --config /home/root/config.json --mock
```

### `systemd` 등록 (AI-G C++ 버전)
```bash
scp aig/cpp/deploy/smtm-aig-cpp.service root@10.10.16.131:/etc/systemd/system/smtm-aig.service
ssh root@10.10.16.131 "systemctl daemon-reload && systemctl enable --now smtm-aig && journalctl -u smtm-aig -f"
```

## 3. Python 버전 실행 방법 (PC 테스트용)

### 의존성 설치
```bash
pip install -r aig/requirements.txt
```

### AI-G 보드 / PC 실행
저장소 루트에서 실행합니다:

```bash
# 자동 백엔드 선택 (net.so+libaig_npu.so -> onnx -> mock)
python -m aig.aig_server --config aig/config.example.json --backend auto

# ONNXRuntime 단독 테스트 (PC)
python -m aig.aig_server --config aig/config.example.json --backend onnx

# 브로커 없이 드라이런
python -m aig.aig_server --config aig/config.example.json --backend mock --no-mqtt
```

### `systemd` 등록 (TOPST AI-G 보드)
```bash
sudo cp aig/smtm-aig.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now smtm-aig
journalctl -u smtm-aig -f
```

## 4. 단독 검증 방법 (ICD 8.1절)

1. 로컬 Mosquitto 실행 (`mosquitto -p 1883 -v`) 및 구독 확인:
   ```bash
   mosquitto_sub -h 127.0.0.1 -t "team01/#" -v
   ```
2. AI-G 서버 실행 (`127.0.0.1` 브로커를 바라보는 테스트 설정 또는 `--backend mock/onnx`):
   ```bash
   python -m aig.aig_server --config aig/config.example.json --backend mock
   ```
3. Pi 5 송신 시뮬레이터 실행 (`cam1`, `cam2` 동시 송신):
   ```bash
   python -m aig.mock_pi_sender --host 127.0.0.1 --port 5000 --cams cam1 cam2 --fps 15
   ```

## 5. 테스트 실행

```bash
python -m unittest discover -s aig/tests -v
```

> 모델 파일(`net.so`, `.onnx`)은 Git에 올리지 않습니다.
