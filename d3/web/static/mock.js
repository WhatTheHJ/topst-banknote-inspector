// 디자인 확인용 예시 데이터. 실제 측정값이 아니며, 기능 연결 때 지운다.
{
  const now = Date.now() / 1000;
  // 권종, 남은 면적(%), 신뢰도, 추론(ms)
  const notes = [
    [50000, 82.3, .91, 12], [10000, 61.8, .94, 12], [5000, 97.2, .96, 11], [1000, 34.5, .83, 13],
    [10000, 88.1, .95, 12], [null, 0, .31, 12], [50000, 52.4, .89, 12], [1000, 99.0, .97, 11],
    [5000, 71.6, .9, 12], [10000, 93.7, .95, 12], [50000, 98.4, .97, 12], [1000, 76.2, .88, 13],
  ];
  const make = ([denom, area, conf, ms], i) => {
    const verdict = !denom ? "unknown" : area >= 75 ? "full" : area >= 40 ? "half" : "void";
    const amount = verdict === "full" ? denom : verdict === "half" ? denom / 2 : 0;
    return { note_id: `MOCK-${i}`, ts: now - 4 - i * 23, denom, area_ratio: area, verdict, amount, conf, infer_ms: ms };
  };
  const ok = { online: true, stream: "up", fps: 10.8, temp: 54 };
  // 고른 지폐를 맨 앞으로 옮겨 최근 판정으로 보여 준다
  const first = k => [notes[k], ...notes.filter((_, i) => i !== k)].map(make);
  const states = {
    전액: { status: ok, judgments: first(0) },
    반액: { status: ok, judgments: first(1) },
    무효: { status: ok, judgments: first(3) },
    "판정 불가": { status: ok, judgments: first(5) },
    "대기 중": { status: ok, judgments: [] },
    "카메라 끊김": { status: { ...ok, stream: "down" }, judgments: first(2) },
    "AI-G 끊김": { status: { online: false }, judgments: first(0) },
  };
  const show = name => {
    render(states[name]);
    document.getElementById("camera").classList.toggle("waiting", name === "대기 중");
    document.querySelectorAll("#preview button").forEach(b => b.setAttribute("aria-pressed", b.textContent === name));
  };
  for (const name of Object.keys(states)) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = name; b.onclick = () => show(name);
    document.getElementById("preview").append(b);
  }
  const wanted = decodeURIComponent(location.hash.slice(1));
  show(wanted in states ? wanted : "전액");
}
