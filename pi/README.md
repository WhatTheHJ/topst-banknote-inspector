# pi/ — Raspberry Pi 5 영상 송출

640×480, 초당 10장 이상 (IF-01).
## 카메라 송출 실행

Raspberry Pi 5에 USB 카메라를 연결하고, OpenCV가 설치된 환경에서 `pi/` 폴더의 `stream.py`를 실행한다.

```bash
python3 stream.py --camera 0
```

- 브라우저 미리보기: `http://<PI_IP>:8080/`
- AI-G 수신용 스트림: `http://<PI_IP>:8080/stream.mjpg`

## 평가 사진 송출

`photos/` 폴더에 JPG 또는 PNG를 넣고 실행한다.
사진은 파일명 순서대로 반복 송출된다.

```bash
python3 stream.py --photos photos
```

## 확인한 내용

- Pi 5에서 USB 카메라 영상 송출 및 브라우저 미리보기 확인
- AI-G에서 스트림을 받아 JPEG 프레임 한 장 저장 확인
- 실측 결과 640×480, 평균 10.84 FPS (Windows PC에서 10.05초 동안 109프레임 수신)


## 평가 사진 파일명 전송

- X-Sample-Id: 평가 사진 순서 번호
- X-Sample-Name: 원본 이미지 파일명
- 파일명은 URL 인코딩하여 전송
- 수신 측에서 urllib.parse.unquote()로 파일명 복원
- 실시간 카메라 모드에서는 위 두 헤더를 전송하지 않음

## 의존성 설치

pip install -r requirements.txt
