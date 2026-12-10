-- docs/project.md 4-2장. 문서를 먼저 고친 뒤 이 파일을 고친다.
CREATE TABLE IF NOT EXISTS judgments (
    note_id     TEXT    PRIMARY KEY,   -- 중복 수신 거르기 (QoS 1)
    ts          REAL    NOT NULL,      -- AI-G 판정 시각
    recv_ts     REAL    NOT NULL,      -- D3-G 수신 시각 (NFR-02)
    denom       INTEGER,               -- 권종, 모르면 NULL
    area_ratio  REAL    NOT NULL,      -- 잔존 면적 비율 %
    verdict     TEXT    NOT NULL,      -- full / half / void / unknown
    amount      INTEGER NOT NULL,      -- 판정 금액
    conf        REAL    NOT NULL,      -- 신뢰도
    infer_ms    INTEGER NOT NULL,      -- 추론 시간 (NFR-01)
    source      TEXT    NOT NULL,      -- 평가셋 파일 이름 또는 camera
    model_ver   TEXT    NOT NULL,      -- 모델 버전
    damage_type TEXT                   -- FR-06
);
