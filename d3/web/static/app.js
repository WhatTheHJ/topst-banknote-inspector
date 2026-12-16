// DB(events)의 판정과 장치 상태를 1초마다 읽어 화면에 그린다. 서버는 web/__main__.py
const $ = id => document.getElementById(id);
const GRADE = { full: "전액", half: "반액", void: "무효", error: "판정 불가", wait: "판정 중" };
const DENOM = { 1000: "1천원권", 5000: "5천원권", 10000: "1만원권", 50000: "5만원권" };
const won = n => Number(n).toLocaleString("ko-KR") + "원";
const pct = ratio => (ratio * 100).toFixed(1) + "%";
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const gradeOf = j => (j.refund_grade in GRADE ? j.refund_grade : "error");
const doneOf = j => ["full", "half", "void"].includes(gradeOf(j));  // 면적과 금액이 나온 판정
const denomOf = j => DENOM[j.face_value] || "권종 미확인";
const colorOf = j => (DENOM[j.face_value] ? `var(--w${j.face_value})` : "var(--note)");
const bankOf = j => NODES.find(n => n.cam === j.cam)?.bank ?? j.cam;
const time = ts => {
  const d = new Date(ts * 1000), hms = d.toLocaleTimeString("en-GB");
  return d.toDateString() === new Date().toDateString() ? hms : `${d.toLocaleDateString("sv-SE")} ${hms}`;
};
const inferOf = j => `${Math.round(j.infer_ms)}${j.stage2_ms == null ? "" : ` + ${Math.round(j.stage2_ms)}`}ms`;

// 영상이 판정 때마다 다시 연결되지 않도록 칸은 한 번만 만들고 글자만 바꾼다
$("lanes").innerHTML = NODES.map(n => `
  <section class="lane" id="lane-${n.cam}" aria-label="${esc(n.bank)}">
    <h2>${esc(n.bank)}</h2>
    <div class="result" aria-live="polite"></div>
    <div class="camera"><img alt=""><p role="status">영상 연결하는 중</p></div>
    <div class="detail"></div>
  </section>`).join("");

function renderStatus(data) {
  const item = (name, value, bad) => `<div><dt>${name}</dt><dd class="${bad ? "bad" : ""}">${esc(value)}</dd></div>`;
  if (!data) { $("status").innerHTML = item("대시보드 서버", "연결 끊김", true); return; }
  const { connected, status } = data.mqtt, aig = status.aig, online = Boolean(aig?.online);
  const up = NODES.filter(n => online && status[n.cam]?.online).length;
  $("status").innerHTML =
    (connected ? item("AI-G", online ? "연결됨" : "연결 끊김", !online) : item("MQTT 브로커", "연결 끊김", true)) +
    (online ? item("카메라", `${up}/${NODES.length}곳`, up < NODES.length) : "") +
    (online && aig.npu_ms != null ? item("NPU", `${aig.npu_ms}ms`) : "") +
    (online && aig.temp != null ? item("온도", `${aig.temp}°C`) : "") +
    item("판정 DB", data.db ? "연결됨" : "연결 끊김", !data.db);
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
  const g = gradeOf(j), done = doneOf(j), ratio = j.remaining_ratio;
  const amount = done ? (j.refund_amount == null ? "금액 없음" : won(j.refund_amount))
    : g === "wait" ? "남은 면적 계산 중" : "다시 놓아 주세요";
  result.innerHTML = `<p class="kind">${denomOf(j)}</p><p class="verdict">${GRADE[g]}</p><p class="amount">${amount}</p>`;
  detail.innerHTML = `${done && ratio != null ? `
    <div class="top"><span>남은 면적</span><b>${pct(ratio)}</b></div>
    <div class="bar"><i style="width:${ratio * 100}%"></i>${[40, 75].map(t => `<s class="${ratio * 100 > t ? "in" : ""}" style="left:${t}%"></s>`).join("")}</div>
    <div class="ticks"><span style="left:40%">40% 반액</span><span style="left:75%">75% 전액</span></div>` : ""}
    <p class="meta">${time(j.ts)} 촬영 · 신뢰도 ${Math.round(j.conf * 100)}% · 추론 ${inferOf(j)}</p>`;
}

function renderTotals(totals) {
  const keys = Object.keys(GRADE);
  $("totals").innerHTML = `<h2>은행별 누적 판정 금액</h2>` + NODES.map(n => {
    const own = totals.filter(t => t.cam === n.cam);
    const sum = key => own.reduce((a, t) => a + t[key], 0);
    const count = g => own.filter(t => gradeOf({ refund_grade: t.grade }) === g).reduce((a, t) => a + t.count, 0);
    return `<div class="total"><p><span>${esc(n.bank)} · ${sum("count")}장</span><b>${won(sum("amount"))}</b></p>
      <div class="split">${keys.filter(count).map(g => `<i class="v-${g}" style="flex:${count(g)}" title="${GRADE[g]} ${count(g)}장"></i>`).join("")}</div>
      <p class="counts">${keys.map(g => `<span><i class="key v-${g}"></i>${GRADE[g]} ${count(g)}</span>`).join("")}</p></div>`;
  }).join("");
}

function renderHistory(list) {
  $("rows").innerHTML = list.map(j => {
    const g = gradeOf(j);
    return `<tr><td>${time(j.ts)}</td><td>${esc(bankOf(j))}</td><td><span class="key" style="background:${colorOf(j)}"></span>${denomOf(j)}</td>
      <td class="n">${j.remaining_ratio == null ? "–" : pct(j.remaining_ratio)}</td><td><span class="key v-${g}"></span>${GRADE[g]}</td>
      <td class="n">${j.refund_amount == null ? "–" : won(j.refund_amount)}</td><td class="n extra">${Math.round(j.conf * 100)}%</td><td class="n extra">${inferOf(j)}</td></tr>`;
  }).join("") || `<tr><td colspan="8" class="empty">아직 판정한 지폐가 없습니다.</td></tr>`;
}

{
  let shown = null;
  const load = async () => {
    try {
      const res = await fetch("/api/summary", { cache: "no-store", signal: AbortSignal.timeout(4000) });
      if (!res.ok) throw new Error(res.status);
      const data = await res.json(), text = JSON.stringify(data.db);
      if (data.db && text !== shown) {  // 판정이 바뀌었을 때만 다시 그린다
        for (const n of NODES) renderLane(n, data.db.latest[n.cam]);
        renderTotals(data.db.totals);
        renderHistory(data.db.history);
        shown = text;
      }
      renderStatus(data);
    } catch (e) {
      console.error(e);
      renderStatus(null);  // 마지막 판정은 화면에 그대로 둔다
    }
    setTimeout(load, 1000);
  };
  for (const n of NODES) renderLane(n);
  load();
}
