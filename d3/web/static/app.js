// 화면 그리기만 담당한다. render()에 아래 모양의 값을 넘기면 된다.
// { status: {online, stream, fps, temp} | null, judgments: [최신순, DB judgments 한 줄과 같은 이름] }
// status의 항목 이름은 임시다. IF-05 메시지 형식이 정해지면 맞춘다.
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

function renderStatus(s) {
  const online = Boolean(s && s.online);
  const streamUp = online && s.stream === "up";
  const item = (name, value, bad) => `<div><dt>${name}</dt><dd class="${bad ? "bad" : ""}">${esc(value)}</dd></div>`;
  $("status").innerHTML =
    item("AI-G", online ? "연결됨" : "연결 끊김", !online) +
    item("카메라", streamUp ? "수신 중" : online ? "끊김" : "확인 불가", !streamUp) +
    item("처리 속도", online ? `초당 ${s.fps}장` : "–") +
    item("온도", online ? `${s.temp}°C` : "–");
  $("camera").classList.toggle("down", !streamUp);
  $("cameraState").textContent = streamUp ? "실시간 영상" : "영상 연결을 확인하세요";
}

function renderLatest(j) {
  const el = $("latest");
  if (!j) {
    el.style.backgroundColor = "var(--note)";
    el.innerHTML = `<p class="kind">판정 대기 중</p><div><p class="verdict">지폐를<br>놓아 주세요</p></div><p class="meta">카메라 아래에 한 장씩 놓으면 결과가 여기에 나옵니다.</p>`;
    return;
  }
  const v = verdictOf(j), known = v !== "unknown";
  const ratio = Math.max(0, Math.min(100, Number(j.area_ratio)));
  el.style.backgroundColor = colorOf(j);
  el.innerHTML = `
    <p class="kind">${denomOf(j)}</p>
    <div><p class="verdict">${VERDICT[v]}</p>
      <p class="amount">${known ? won(j.amount) : "지폐를 다시 놓아 주세요"}</p></div>
    ${known ? `<div class="gauge">
      <div class="top"><span>남은 면적</span><b>${pct(j.area_ratio)}</b></div>
      <div class="bar"><i style="width:${ratio}%"></i>${[40, 75].map(t => `<s class="${ratio > t ? "in" : ""}" style="left:${t}%"></s>`).join("")}</div>
      <div class="ticks"><span style="left:40%">40% 반액</span><span style="left:75%">75% 전액</span></div>
    </div>` : ""}
    <p class="meta">${clock(j.ts)} 판정 · 신뢰도 ${Math.round(j.conf * 100)}% · 추론 ${esc(j.infer_ms)}ms</p>`;
}

function renderTotals(list) {
  const count = v => list.filter(j => verdictOf(j) === v).length;
  const keys = Object.keys(VERDICT);
  $("totals").innerHTML = `<h2>누적 판정 금액</h2>
    <p class="sum">${won(list.reduce((a, j) => a + j.amount, 0))}</p>
    <p>지폐 ${list.length}장</p>
    <div class="split" aria-hidden="true">${keys.filter(count).map(v => `<i class="v-${v}" style="flex:${count(v)}" title="${VERDICT[v]} ${count(v)}장"></i>`).join("")}</div>
    <ul>${keys.map(v => `<li><span class="key v-${v}"></span>${VERDICT[v]}<b>${count(v)}장</b></li>`).join("")}</ul>`;
}

function renderHistory(list) {
  $("rows").innerHTML = list.slice(0, 20).map(j => {
    const v = verdictOf(j);
    return `<tr><td>${clock(j.ts)}</td><td><span class="key" style="background:${colorOf(j)}"></span>${denomOf(j)}</td>
      <td class="n">${v === "unknown" ? "–" : pct(j.area_ratio)}</td><td><span class="key v-${v}"></span>${VERDICT[v]}</td>
      <td class="n">${won(j.amount)}</td><td class="n extra">${Math.round(j.conf * 100)}%</td><td class="n extra">${esc(j.infer_ms)}ms</td></tr>`;
  }).join("") || `<tr><td colspan="7" class="empty">아직 판정한 지폐가 없습니다.</td></tr>`;
}

function render({ status, judgments }) {
  renderStatus(status);
  renderLatest(judgments[0]);
  renderTotals(judgments);
  renderHistory(judgments);
}
