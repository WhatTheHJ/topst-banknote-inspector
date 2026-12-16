// 디자인 확인용 예시 데이터. 실제 측정값이 아니며, 기능 연결 때 지운다.
{
  const now = Date.now() / 1000;
  // 카메라, 권종, 남은 면적(%), 신뢰도, 추론(ms). 위가 최신
  const notes = [
    ["cam1", 50000, 82.3, .91, 12], ["cam2", 10000, 61.8, .94, 12], ["cam2", 5000, 97.2, .96, 11], ["cam1", 1000, 34.5, .83, 13],
    ["cam1", 10000, 88.1, .95, 12], ["cam2", null, 0, .31, 12], ["cam1", 50000, 52.4, .89, 12], ["cam2", 1000, 99.0, .97, 11],
    ["cam2", 5000, 71.6, .9, 12], ["cam1", 10000, 93.7, .95, 12], ["cam2", 50000, 98.4, .97, 12], ["cam1", 1000, 76.2, .88, 13],
  ];
  const make = ([cam, denom, area, conf, ms], i) => {
    const verdict = !denom ? "unknown" : area >= 75 ? "full" : area >= 40 ? "half" : "void";
    const amount = verdict === "full" ? denom : verdict === "half" ? denom / 2 : 0;
    return { note_id: `MOCK-${i}`, cam, ts: now - 4 - i * 11, denom, area_ratio: area, verdict, amount, conf, infer_ms: ms };
  };
  // 고른 지폐들을 맨 앞으로 옮겨 각 은행의 최근 판정으로 보여 준다
  const first = (...k) => [...k.map(i => notes[i]), ...notes.filter((_, i) => !k.includes(i))].map(make);
  const ok = { online: true, streams: { cam1: "up", cam2: "up" }, fps: 20.4, temp: 58 };
  const states = {
    "전액 · 반액": { status: ok, judgments: first(0, 1) },
    "무효 · 전액": { status: ok, judgments: first(3, 2) },
    "전액 · 판정 불가": { status: ok, judgments: first(4, 5) },
    "B은행 대기": { status: ok, judgments: first(0).filter(j => j.cam === "cam1") },
    "모두 대기": { status: ok, judgments: [] },
    "AI-G가 B은행 영상 못 받음": { status: { ...ok, streams: { cam1: "up", cam2: "down" } }, judgments: first(0, 1) },
    "AI-G 끊김": { status: { online: false }, judgments: first(0, 1) },
  };
  const names = Object.keys(states);
  const show = name => {
    render(states[name]);
    document.querySelectorAll("#preview button").forEach(b => b.setAttribute("aria-pressed", b.textContent === name));
  };
  for (const name of names) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = name; b.onclick = () => show(name);
    document.getElementById("preview").append(b);
  }
  show(names[Number(location.hash.slice(1))] ?? names[0]);  // index.html#2 처럼 열면 세 번째 상태
}
