"""대시보드 서버: events DB를 읽기 전용으로 보여 준다.  실행: cd d3 && python3 -m web"""
import json
import os
import sqlite3
from contextlib import closing
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# root로 실행해도 허브(topst 계정)의 DB를 읽도록 ~ 대신 전체 경로를 쓴다
DB_PATH = Path(os.environ.get("SMTM_DB", "/home/topst/smtm/data/smtm.db"))
PORT = int(os.environ.get("SMTM_WEB_PORT", "8000"))
STATIC = Path(__file__).resolve().parent / "static"
COLUMNS = ("id, cam, ts, conf, infer_ms, face_value, "
           "remaining_ratio, refund_grade, refund_amount, stage2_ms")


def summary(db_path):
    """화면에 필요한 값 전부. leave는 같은 지폐의 두 번째 줄이라 enter만 센다."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as conn:
        conn.row_factory = sqlite3.Row

        def rows(sql, *args):
            return [dict(r) for r in conn.execute(sql, args)]

        recent = f"SELECT {COLUMNS} FROM events WHERE kind = 'enter' {{}} ORDER BY ts DESC, recv_ts DESC LIMIT {{}}"
        cams = [r["cam"] for r in rows("SELECT DISTINCT cam FROM events WHERE kind = 'enter'")]
        return {
            "history": rows(recent.format("", 20)),
            # 한쪽 은행만 바쁘면 history에 다른 은행이 없을 수 있어 따로 읽는다
            "latest": {cam: rows(recent.format("AND cam = ?", 1), cam)[0] for cam in cams},
            "totals": rows("SELECT cam, refund_grade AS grade, COUNT(*) AS count, "
                           "COALESCE(SUM(refund_amount), 0) AS amount "
                           "FROM events WHERE kind = 'enter' GROUP BY cam, refund_grade"),
        }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, db_path=DB_PATH, **kwargs):
        self.db_path = db_path
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] != "/api/summary":
            super().do_GET()
            return
        try:
            status, data = 200, summary(self.db_path)
        except sqlite3.Error as e:
            self.log_error("DB 읽기 실패 %s: %s", self.db_path, e)
            status, data = 503, {"error": "DB를 읽을 수 없음"}
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # 파일을 고치면 새로고침만으로 반영되게 한다
        super().end_headers()

    def log_request(self, *_):
        pass  # 1초마다 조회하므로 정상 요청은 남기지 않는다


def main():
    print(f"대시보드 http://0.0.0.0:{PORT}/  DB {DB_PATH}", flush=True)
    with ThreadingHTTPServer(("0.0.0.0", PORT), partial(Handler, db_path=DB_PATH)) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
