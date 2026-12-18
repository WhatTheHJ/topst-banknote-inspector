"""대시보드 서버: events DB와 MQTT 화면·상태를 보여 준다. DB는 판정을 삭제할 때만 쓴다.  실행: cd d3 && python3 -m web"""
import hmac
import json
import logging
import math
import os
import re
import sqlite3
from contextlib import closing
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .live import Live

TEAM = os.environ.get("SMTM_TEAM", "smtm")   # 토픽 접두어. AI-G와 같아야 한다
BROKER = os.environ.get("SMTM_BROKER", "127.0.0.1")
# root로 실행해도 허브(topst 계정)의 DB를 읽도록 ~ 대신 전체 경로를 쓴다
DB_PATH = Path(os.environ.get("SMTM_DB", "/home/topst/smtm/data/smtm.db"))
PORT = int(os.environ.get("SMTM_WEB_PORT", "8000"))
PASSWORD = os.environ.get("SMTM_WEB_PASSWORD", "")  # 삭제 비밀번호. 비어 있으면 삭제할 수 없다
MAX_ROWS = 500  # 한 번에 보여 주거나 지울 수 있는 판정 수
CONF_MIN, CONF_MAX = 0.01, 0.99
TARGET_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
FRAME_WAIT = 4  # 초. 이 시간 동안 새 화면이 없으면 끊긴 것으로 본다
SNAP_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # 허브의 id 규칙과 같다. 경로와 와일드카드 문자를 막는다
SNAP_NAME = re.compile(r"(.*?)(?:_\d+_[FB]_\d+pct)?\.jpg", re.S | re.I)  # 1번 묶음이 id
STATIC = Path(__file__).resolve().parent / "static"
COLUMNS = ("id, cam, ts, label, conf, box, infer_ms, face_value, "
           "remaining_ratio, refund_grade, refund_amount, stage2_ms")


def summary(db_path, cam="", value="", grade="", limit=20):
    """화면에 필요한 값 전부. leave는 같은 지폐의 두 번째 줄이라 enter만 센다.

    cam·value(권종)·grade는 이력(history, count)만 거른다. 빈 값이면 전체.
    """
    where, args = "", []
    # 등급이 없는 줄은 화면에서 판정 불가로 보이므로 error로 찾는다
    for column, want in (("cam", cam), ("face_value", value), ("COALESCE(refund_grade, 'error')", grade)):
        if want:
            where += f" AND {column} = ?"
            args.append(want)
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
        conn.row_factory = sqlite3.Row

        def rows(sql, *args):
            return [dict(r) for r in conn.execute(sql, args)]

        recent = f"SELECT {COLUMNS} FROM events WHERE kind = 'enter' {{}} ORDER BY ts DESC, recv_ts DESC LIMIT {{}}"
        cams = [r["cam"] for r in rows("SELECT DISTINCT cam FROM events WHERE kind = 'enter'")]
        return {
            "history": rows(recent.format(where, limit), *args),
            "count": rows(f"SELECT COUNT(*) AS n FROM events WHERE kind = 'enter'{where}", *args)[0]["n"],
            # 한쪽 은행만 바쁘면 history에 다른 은행이 없을 수 있어 따로 읽는다
            "latest": {cam: rows(recent.format("AND cam = ?", 1), cam)[0] for cam in cams},
            "totals": rows("SELECT cam, refund_grade AS grade, COUNT(*) AS count, "
                           "COALESCE(SUM(refund_amount), 0) AS amount "
                           "FROM events WHERE kind = 'enter' GROUP BY cam, refund_grade"),
        }


def find_snap(snap_dir, event_id):
    """판정에 쓴 사진 경로. 이름은 {id}.jpg 또는 {id}_{권종}_{면}_{신뢰도}pct.jpg. 없으면 None."""
    if not SNAP_ID.fullmatch(event_id):
        return None
    exact = Path(snap_dir) / f"{event_id}.jpg"
    # id 뒤에 _를 붙여 찾아야 0012가 00123의 사진과 섞이지 않는다
    return next(iter(sorted(Path(snap_dir).glob(f"{event_id}_*.jpg"))), exact if exact.is_file() else None)


def delete_events(db_path, ids):
    """판정과 짝이 되는 leave, 사진을 지운다. (지운 id 목록, 못 지운 사진 수)를 돌려준다."""
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"   # 없는 DB를 새로 만들지 않는다
    deleted = []
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn, conn:
        for event_id in ids:
            # 판정 중(wait)이면 2단계 추론이 사진을 읽고 있을 수 있어 지우지 않는다
            cur = conn.execute("DELETE FROM events WHERE id = ? AND kind = 'enter' "
                               "AND refund_grade IS NOT 'wait'", (event_id,))
            if cur.rowcount:
                conn.execute("DELETE FROM events WHERE enter_id = ?", (event_id,))
                deleted.append(event_id)
    # DB 삭제가 확정된 뒤에 사진을 지워야 사진 없는 판정이 남지 않는다
    failed, gone = 0, set(deleted)
    for path in list((Path(db_path).parent / "snap").glob("*.jpg")):   # 여러 건이어도 폴더는 한 번만 읽는다
        # id에 권종·신뢰도가 이미 붙어 있으면 파일 이름 전체가 id다
        if path.stem not in gone and SNAP_NAME.fullmatch(path.name)[1] not in gone:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            logging.error("사진 삭제 실패 %s: %s", path, e)
            failed += 1
    return deleted, failed


def parse_conf_request(msg):
    """신뢰도 변경 요청을 검증해 (target, conf)로 돌려준다. 잘못됐으면 ValueError."""
    if not isinstance(msg, dict):
        raise ValueError("JSON 객체가 아님")
    target = msg.get("target", "all")
    if not isinstance(target, str) or (target != "all" and not TARGET_RE.fullmatch(target)):
        raise ValueError("잘못된 대상")
    conf = msg.get("conf")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
        raise ValueError("잘못된 신뢰도")
    val = float(conf)
    if not CONF_MIN <= val <= CONF_MAX:
        raise ValueError("신뢰도 범위 오류")
    return target, round(val, 2)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, db_path, live, **kwargs):
        self.db_path, self.live = db_path, live
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        try:
            if url.path == "/api/summary":
                self.send_summary(parse_qs(url.query))
            elif url.path.startswith("/api/frame/"):
                self.send_frame(url.path.rsplit("/", 1)[1], parse_qs(url.query).get("after", [""])[0])
            elif url.path.startswith("/api/snap/"):
                self.send_snap(url.path.rsplit("/", 1)[1])
            else:
                super().do_GET()
        except ConnectionError:
            pass  # 브라우저가 창을 닫음

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path == "/api/delete":
                self.send_json(*self.delete())
            elif path == "/api/conf":
                self.send_json(*self.update_conf())
            else:
                self.send_error(404)
        except ConnectionError:
            pass

    def update_conf(self):
        """(HTTP 상태, 응답). 본문은 {"target": "all"|"cam1", "conf": 0.60}"""
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= 4096:
                raise ValueError("본문 크기")
            target, conf = parse_conf_request(json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, TypeError):
            return 400, {"error": "잘못된 요청입니다 (신뢰도는 0.01~0.99 범위여야 합니다)"}
        if not self.live.connected:
            return 503, {"error": "MQTT 브로커에 연결되지 않았습니다"}
        if not self.live.status.get("aig", {}).get("online"):
            return 503, {"error": "AI-G가 연결되어 있지 않습니다"}
        cmd = {"schema_version": "1.0", "target": target, "set": {"conf": conf}}
        if not self.live.publish_cmd(cmd):
            return 503, {"error": "AI-G로 설정을 보내지 못했습니다"}
        logging.info("신뢰도 기준 변경 %s: target=%s conf=%.2f", self.client_address[0], target, conf)
        return 200, {"target": target, "conf": conf}

    def delete(self):
        """(HTTP 상태, 응답). 본문은 {"ids": [...], "password": "..."}"""
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= 65536:
                raise ValueError("본문 크기")
            msg = json.loads(self.rfile.read(size))
            ids, password = msg["ids"], msg["password"]
            if not (isinstance(ids, list) and 0 < len(ids) <= MAX_ROWS and isinstance(password, str)
                    and all(isinstance(i, str) for i in ids)):
                raise ValueError("형식")
        except (ValueError, KeyError, TypeError):
            return 400, {"error": "잘못된 요청입니다"}
        if not PASSWORD:
            return 403, {"error": "서버에 삭제 비밀번호(SMTM_WEB_PASSWORD)가 설정되지 않았습니다"}
        if not hmac.compare_digest(password.encode("utf-8", "replace"), PASSWORD.encode("utf-8", "replace")):
            return 403, {"error": "비밀번호가 맞지 않습니다"}
        try:
            deleted, failed = delete_events(self.db_path, ids)
        except sqlite3.Error as e:
            self.log_error("판정 삭제 실패 %s: %s", self.db_path, e)
            return 500, {"error": "DB에서 삭제하지 못했습니다. 서버 로그를 확인하세요"}
        logging.info("판정 삭제 %s: %s", self.client_address[0], ", ".join(deleted) or "없음")
        return 200, {"deleted": deleted, "photo_failed": failed}

    def send_summary(self, query):
        cam, value, grade, limit = (query.get(k, [""])[0] for k in ("cam", "value", "grade", "limit"))
        try:
            limit = max(1, min(int(limit), MAX_ROWS))
        except ValueError:
            limit = 20
        try:
            db = summary(self.db_path, cam, value, grade, limit)
        except sqlite3.Error as e:
            self.log_error("DB 읽기 실패 %s: %s", self.db_path, e)
            db = None
        self.send_json(200, {"db": db, "mqtt": self.live.summary()})

    def send_json(self, status, data):
        self.send_body(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status=status)

    def send_frame(self, cam, after):
        """새 화면이 올 때까지 기다렸다가 한 장을 보낸다. 없으면 204."""
        frame = self.live.wait_frame(cam, int(after) if after.isdecimal() else None, FRAME_WAIT)
        if frame is None:
            self.send_response(204)
            self.end_headers()
            return
        self.send_body(frame[1], "image/jpeg", {"X-Seq": str(frame[0])})

    def send_snap(self, event_id):
        path = find_snap(Path(self.db_path).parent / "snap", event_id)
        try:
            body = path.read_bytes() if path else None
        except OSError as e:   # 권한 없음, 찾은 직후 이름이 바뀜 등
            self.log_error("사진 읽기 실패 %s: %s", path, e)
            body = None
        if body is None:
            self.send_error(404)
            return
        self.send_body(body, "image/jpeg")

    def send_body(self, body, content_type, headers=None, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # 파일을 고치면 새로고침만으로 반영되게 한다
        super().end_headers()

    def log_request(self, *_):
        pass  # 1초마다 조회하므로 정상 요청은 남기지 않는다


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    live = Live(TEAM)
    live.start(BROKER)
    print(f"대시보드 http://0.0.0.0:{PORT}/  DB {DB_PATH}  MQTT {BROKER} {TEAM}/#", flush=True)
    with ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler, db_path=DB_PATH, live=live)) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
