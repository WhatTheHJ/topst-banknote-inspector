# Show Me The Money — 화폐 비전 인식


| 폴더 | 내용 |
|---|---|
| `train/` | 학습·평가셋·ONNX·NPU 변환 |
| `train/preprocess/` | 데이터 전처리·합성 |
| `train/research_report/` | 모델 비교·최적화 실험 리포트 및 모델 선정 근거 |
| `aig/` | AI-G 추론·판정·MQTT 발행 |
| `pi/` | Raspberry Pi 영상 송출 |
| `d3/` | D3-G 브로커·수신·DB |
| `docs/` | 문서·시험 결과·발표 자료 |

- 데이터, 모델 파일(`.pt` `.onnx` `net.so`), DB 파일, 비밀번호는 올리지 않는다.

## Git 규칙

### 브랜치
| 브랜치 | 용도 |
|---|---|
| `main` | 보호됨. 직접 push 금지 |
| `develop` | 개발 통합 브랜치. PR로만 합침 |
| 개인 브랜치 | 각자 작업용. `develop`에서 만든다 |

### 작업 순서
```bash
git checkout develop && git pull            # 1. 최신 develop 받기
git checkout -b <개인 브랜치>                # 2. 개인 브랜치 만들기
git add <파일> && git commit -m "feat: ..."  # 3. 작업 후 커밋
git push -u origin <개인 브랜치>             # 4. 개인 브랜치 push
```
5. GitHub에서 **개인 브랜치 → `develop`** 으로 PR을 만든다.

### 커밋 메시지
| 종류 | 형식 | 예시 |
|---|---|---|
| 새 기능 | `feat: 내용` | `feat: D3 허브 중복 note_id 무시` |
| 수정 | `fix: 내용` | `fix: 스트림 재연결 간격 수정` |
