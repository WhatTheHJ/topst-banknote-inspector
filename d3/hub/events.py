"""event 메시지를 검사해 events 테이블 한 줄로 바꾼다 (docs/project.md 3-3장)."""
import base64
import json
import re

# AI-G 1단계 모델의 클래스 순서 (IF-06)
LABELS = ("1000_F", "1000_B", "5000_F", "5000_B", "10000_F", "10000_B", "50000_F", "50000_B")
REQUIRED = {
    "enter": ("id", "cam", "ts", "cls_id", "label", "infer_ms", "conf", "box", "count", "image"),
    "leave": ("id", "cam", "ts", "cls_id", "label", "infer_ms", "dwell"),
}
ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")  # id가 사진 파일 이름이 되므로 경로 문자를 막는다


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse(msg, cam):
    """(저장할 줄, 사진 바이트 또는 None)을 돌려준다. 형식이 틀리면 ValueError."""
    if not isinstance(msg, dict):
        raise ValueError("JSON 객체가 아님")
    kind = msg.get("kind")
    if kind not in ("enter", "leave"):
        raise ValueError(f"알 수 없는 kind: {kind!r}")
    missing = [k for k in REQUIRED[kind] if msg.get(k) is None]
    if missing:
        raise ValueError(f"필수 항목 없음 {missing}")
    if not isinstance(msg["id"], str) or not ID_RE.fullmatch(msg["id"]):
        raise ValueError(f"잘못된 id: {msg['id']!r}")
    if msg["cam"] != cam:
        raise ValueError(f"토픽({cam})과 cam({msg['cam']!r})이 다름")
    numbers = ("ts", "infer_ms") + (("conf", "count") if kind == "enter" else ("dwell",))
    bad = [k for k in numbers if not _is_number(msg[k])]
    if bad:
        raise ValueError(f"숫자가 아님 {bad}")
    cls_id, label = msg["cls_id"], msg["label"]
    if type(cls_id) is not int or not 0 <= cls_id < len(LABELS) or LABELS[cls_id] != label:
        raise ValueError(f"cls_id와 label이 맞지 않음: {cls_id!r}, {label!r}")

    row = {k: msg[k] for k in ("id", "cam", "kind", "ts", "cls_id", "label", "infer_ms")}
    if kind == "leave":
        row["dwell"] = msg["dwell"]
        return row, None

    box = msg["box"]
    if not (isinstance(box, list) and len(box) == 4 and all(_is_number(v) for v in box)
            and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError(f"잘못된 box: {box!r}")
    try:
        image = base64.b64decode(msg["image"], validate=True)
    except (TypeError, ValueError) as e:
        raise ValueError("image가 Base64가 아님") from e
    if not image.startswith(b"\xff\xd8"):
        raise ValueError("image가 JPEG가 아님")

    row.update(
        conf=msg["conf"], box=json.dumps(box), count=msg["count"],
        face_value=int(label.split("_")[0]), source=msg.get("source"),
        model_ver=msg.get("model_ver"), refund_grade="wait",
    )
    return row, image
