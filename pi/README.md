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
