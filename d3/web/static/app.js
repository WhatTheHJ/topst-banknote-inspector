// 화면 그리기만 담당한다. render()에 아래 모양의 값을 넘기면 된다.
// { status: {online, streams: {cam1: "up"}, fps, temp} | null,
//   judgments: [최신순, DB judgments 한 줄과 같은 이름 + cam] }
// cam과 status의 항목 이름은 임시다. IF-03, IF-05 메시지 형식이 정해지면 맞춘다.
const $ = id => document.getElementById(id);
const VERDICT = { full: "전액", half: "반액", void: "무효", unknown: "판정 불가" };
const DENOM = { 1000: "1천원권", 5000: "5천원권", 10000: "1만원권", 50000: "5만원권" };
const won = n => Number(n).toLocaleString("ko-KR") + "원";
const pct = n => Number(n).toFixed(1) + "%";
const clock = ts => new Date(ts * 1000).toLocaleTimeString("en-GB");
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const verdictOf = j => (j.verdict in VERDICT ? j.verdict : "unknown");
const denomOf = j => DENOM[j.denom] || "권종 미확인";
const colorOf = j => (DENOM[j.denom] ? `var(--w${j.denom})` : "var(--note)");
const bankOf = j => NODES.find(n => n.cam === j.cam)?.bank ?? j.cam ?? "미지정";

// 영상이 판정 때마다 다시 연결되지 않도록 칸은 한 번만 만들고 글자만 바꾼다
$("lanes").innerHTML = NODES.map(n => `
  <section class="lane" id="lane-${n.cam}" aria-label="${esc(n.bank)}">
    <h2>${esc(n.bank)}</h2>
    <div class="result" aria-live="polite"></div>
    <div class="camera"><img alt=""><p role="status">영상 연결하는 중</p></div>
    <div class="detail"></div>
  </section>`).join("");

function renderStatus(s) {
  const online = Boolean(s && s.online);
  const up = NODES.filter(n => online && s.streams?.[n.cam] === "up").length;
  const item = (name, value, bad) => `<div><dt>${name}</dt><dd class="${bad ? "bad" : ""}">${esc(value)}</dd></div>`;
  $("status").innerHTML =
    item("AI-G", online ? "연결됨" : "연결 끊김", !online) +
    item("AI-G 영상 수신", online ? `${up}/${NODES.length}곳` : "확인 불가", up < NODES.length) +
    item("처리 속도", online ? `초당 ${s.fps}장` : "–") +
    item("온도", online ? `${s.temp}°C` : "–");
}

function renderLane(node, j) {
  const lane = $(`lane-${node.cam}`);
  const result = lane.querySelector(".result"), detail = lane.querySelector(".detail");
  lane.style.backgroundColor = j ? colorOf(j) : "var(--note)";
  if (!j) {
    result.innerHTML = `<p class="kind">판정 대기 중</p><p class="verdict">대기</p><p class="amount">지폐를 놓아 주세요</p>`;
    detail.innerHTML = "";
    return;
  }
  const v = verdictOf(j), known = v !== "unknown";
  const ratio = Math.max(0, Math.min(100, Number(j.area_ratio)));
  result.innerHTML = `<p class="kind">${denomOf(j)}</p><p class="verdict">${VERDICT[v]}</p>
    <p class="amount">${known ? won(j.amount) : "다시 놓아 주세요"}</p>`;
  detail.innerHTML = `${known ? `
    <div class="top"><span>남은 면적</span><b>${pct(j.area_ratio)}</b></div>
    <div class="bar"><i style="width:${ratio}%"></i>${[40, 75].map(t => `<s class="${ratio > t ? "in" : ""}" style="left:${t}%"></s>`).join("")}</div>
    <div class="ticks"><span style="left:40%">40% 반액</span><span style="left:75%">75% 전액</span></div>` : ""}
    <p class="meta">${clock(j.ts)} 판정 · 신뢰도 ${Math.round(j.conf * 100)}% · 추론 ${esc(j.infer_ms)}ms</p>`;
}

function renderTotals(list) {
  const keys = Object.keys(VERDICT);
  $("totals").innerHTML = `<h2>은행별 누적 판정 금액</h2>` + NODES.map(n => {
    const own = list.filter(j => j.cam === n.cam);
    const count = v => own.filter(j => verdictOf(j) === v).length;
    return `<div class="total"><p><span>${esc(n.bank)} · ${own.length}장</span><b>${won(own.reduce((a, j) => a + j.amount, 0))}</b></p>
      <div class="split">${keys.filter(count).map(v => `<i class="v-${v}" style="flex:${count(v)}" title="${VERDICT[v]} ${count(v)}장"></i>`).join("")}</div>
      <p class="counts">${keys.map(v => `<span><i class="key v-${v}"></i>${VERDICT[v]} ${count(v)}</span>`).join("")}</p></div>`;
  }).join("");
}

function renderHistory(list) {
  $("rows").innerHTML = list.slice(0, 20).map(j => {
    const v = verdictOf(j);
    return `<tr><td>${clock(j.ts)}</td><td>${esc(bankOf(j))}</td><td><span class="key" style="background:${colorOf(j)}"></span>${denomOf(j)}</td>
      <td class="n">${v === "unknown" ? "–" : pct(j.area_ratio)}</td><td><span class="key v-${v}"></span>${VERDICT[v]}</td>
      <td class="n">${won(j.amount)}</td><td class="n extra">${Math.round(j.conf * 100)}%</td><td class="n extra">${esc(j.infer_ms)}ms</td></tr>`;
  }).join("") || `<tr><td colspan="8" class="empty">아직 판정한 지폐가 없습니다.</td></tr>`;
}

function render({ status, judgments }) {
  renderStatus(status);
  for (const n of NODES) renderLane(n, judgments.find(j => j.cam === n.cam));
  renderTotals(judgments);
  renderHistory(judgments);
}
