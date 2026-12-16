-- docs/project.md 4-2장. 문서를 먼저 고친 뒤 이 파일을 고친다.
CREATE TABLE IF NOT EXISTS events (
    id              TEXT    PRIMARY KEY,   -- cam1-1734150001-0001, 중복 수신 거르기 (QoS 1)
    cam             TEXT    NOT NULL,      -- cam1 / cam2
    kind            TEXT    NOT NULL CHECK (kind IN ('enter', 'leave')),
    ts              REAL    NOT NULL,      -- 원본 프레임 시각
    recv_ts         REAL    NOT NULL,      -- D3-G 수신 시각 (NFR-02)
    cls_id          INTEGER NOT NULL CHECK (cls_id BETWEEN 0 AND 7),
    label           TEXT    NOT NULL,      -- 권종_면, 예: 10000_F
    infer_ms        REAL    NOT NULL,      -- AI-G 1단계 처리 시간 (NFR-01)

    -- enter에만 있는 값
    conf            REAL,                  -- 1단계 신뢰도 0~1
    box             TEXT,                  -- 원본 기준 정규화 좌표 JSON [x1,y1,x2,y2]
    count           INTEGER,               -- 같은 클래스 검출 개수
    face_value      INTEGER,               -- 액면가 (원)
    source          TEXT,                  -- 평가셋 파일 이름 또는 camera (NFR-03)
    model_ver       TEXT,                  -- 1단계 모델 버전

    -- 2단계(D3-G) 결과. 추론 전에는 refund_grade만 wait
    remaining_ratio REAL CHECK (remaining_ratio BETWEEN 0 AND 1),
    refund_grade    TEXT CHECK (refund_grade IN ('wait', 'full', 'half', 'void', 'error')),
    refund_amount   INTEGER,               -- 환불액 (원)
    stage2_ms       REAL,                  -- 2단계 추론 시간

    -- leave에만 있는 값
    dwell           REAL,                  -- 머문 시간 (초)
    enter_id        TEXT                   -- 짝이 되는 enter의 id (D3-G가 찾아서 채움)
);
