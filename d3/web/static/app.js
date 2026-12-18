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

let latestStatus = {};

function confSummary(status) {
  const vals = NODES.map(n => status[n.cam]?.conf);
  const nums = vals.filter(c => typeof c === "number" && Number.isFinite(c));
  if (!nums.length) return null;
  const formatted = nums.map(c => `${Math.round(c * 100)}%`);
  if (new Set(formatted).size === 1 && nums.length === NODES.length) return formatted[0];
  if (new Set(formatted).size === 1) return formatted[0];
  return vals.map(c => (typeof c === "number" && Number.isFinite(c) ? `${Math.round(c * 100)}%` : "–")).join(" / ");
}

function renderStatus(data) {
  const item = (name, value, bad) => `<div><dt>${name}</dt><dd class="${bad ? "bad" : ""}">${esc(value)}</dd></div>`;
  if (!data) {
    latestStatus = {};
    $("status").innerHTML = item("대시보드 서버", "연결 끊김", true);
    $("conf-open").disabled = true;
    $("conf-open").title = "대시보드 서버 연결 끊김";
    return;
  }
  const { connected, status } = data.mqtt, aig = status.aig, online = Boolean(aig?.online);
  latestStatus = connected ? status : {};
  const up = NODES.filter(n => online && status[n.cam]?.online).length;
  const confText = online ? confSummary(status) : null;
  $("status").innerHTML =
    (connected ? item("AI-G", online ? "연결됨" : "연결 끊김", !online) : item("MQTT 브로커", "연결 끊김", true)) +
    (online ? item("카메라", `${up}/${NODES.length}곳`, up < NODES.length) : "") +
    (online && aig.npu_ms != null ? item("NPU", `${aig.npu_ms}ms`) : "") +
    (online && aig.temp != null ? item("온도", `${aig.temp}°C`) : "") +
    (confText ? item("신뢰도 기준", confText) : "") +
    item("판정 DB", data.db ? "연결됨" : "연결 끊김", !data.db);
  $("conf-open").disabled = !(connected && online);
  $("conf-open").title = connected && online ? "" : "AI-G 연결 시 수정할 수 있습니다";
  if ($("conf").open) renderConfCurrent();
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

// 이력 필터와 더 보기. 조건은 서버에 보내고, 은행별 최신 판정과 누적에는 적용하지 않는다
const PAGE = 20, MAX_ROWS = 500;  // MAX_ROWS는 web/__main__.py와 같다
let limit = PAGE;
const options = (name, title, list) => `<select name="${name}" aria-label="${title}"><option value="">${title} 전체</option>${
  list.map(([value, text]) => `<option value="${value}">${esc(text)}</option>`).join("")}</select>`;
$("filter").innerHTML = options("cam", "은행", NODES.map(n => [n.cam, n.bank])) +
  options("value", "권종", Object.entries(DENOM)) + options("grade", "판정", Object.entries(GRADE));
const filters = () => [...new FormData($("filter"))].filter(([, value]) => value);
$("filter").onsubmit = e => e.preventDefault();
$("filter").onchange = () => {
  limit = PAGE;
  document.querySelector(".scroll").scrollTop = 0;
  load();
};
$("more").onclick = () => { limit = Math.min(limit + PAGE, MAX_ROWS); load(); };
function renderCount(shown, count) {
  $("count").textContent = !count ? "" : shown >= count ? `전체 ${count}건`
    : `${count}건 중 최근 ${shown}건` + (shown >= MAX_ROWS ? " · 더 오래된 기록은 필터로 찾아 주세요" : "");
  $("more").hidden = shown >= count || shown >= MAX_ROWS;
}

// 판정 기록을 누르면 그 판정에 쓴 사진을 보여 준다
let records = [];
const SIDE = { F: "앞면", B: "뒷면" };
function boxOf(j) {
  try {
    const [x1, y1, x2, y2] = JSON.parse(j.box).map(v => v * 100);
    return `left:${x1}%;top:${y1}%;width:${x2 - x1}%;height:${y2 - y1}%`;
  } catch { return null; }  // 위치가 없으면 사진만 보여 준다
}
function renderSnap(j) {
  const g = gradeOf(j), img = $("snap-img"), box = boxOf(j);
  if (img.dataset.id !== j.id) {
    img.dataset.id = j.id;
    $("snap").dataset.state = "load";
    $("snap-note").textContent = "사진 불러오는 중";
    img.src = `/api/snap/${encodeURIComponent(j.id)}`;
  }
  $("snap-box").style.cssText = box ?? "display:none";
  const item = (name, value) => `<div><dt>${name}</dt><dd>${esc(value)}</dd></div>`;
  $("snap-title").textContent = `${denomOf(j)} ${SIDE[j.label?.split("_")[1]] ?? ""}`;
  $("snap-info").innerHTML = item("판정", GRADE[g]) +
    item("남은 면적", j.remaining_ratio == null ? "–" : pct(j.remaining_ratio)) +
    item("금액", j.refund_amount == null ? "–" : won(j.refund_amount)) +
    item("신뢰도", `${Math.round(j.conf * 100)}%`) + item("은행", bankOf(j)) +
    item("시각", time(j.ts)) + item("판정 번호", j.id);
}
$("snap-img").onload = () => { $("snap").dataset.state = "ok"; };
$("snap-img").onerror = () => {
  $("snap").dataset.state = "none";
  $("snap-note").textContent = "저장된 사진이 없습니다";
};
$("rows").onclick = e => {
  if (e.target.closest(".pick")) return;  // 체크박스 칸은 사진을 열지 않는다
  const j = records.find(r => r.id === e.target.closest("tr")?.dataset.id);
  if (!j) return;
  delete $("snap-img").dataset.id;  // 사진이 나중에 저장됐을 수 있어 열 때마다 다시 읽는다
  renderSnap(j);
  $("snap").showModal();
};
$("snap").onclick = e => { if (e.target === $("snap")) $("snap").close(); };  // 창 바깥을 누름

// 체크한 판정을 지운다. 표를 다시 그려도 체크가 남도록 id를 따로 기억한다
const picked = new Set();
const canPick = j => gradeOf(j) !== "wait";  // 판정 중인 것은 서버도 지우지 않는다
function renderPicked() {
  const all = records.filter(canPick).length;
  $("pick-all").checked = all > 0 && picked.size === all;
  $("pick-all").indeterminate = picked.size > 0 && picked.size < all;
  $("pick-all").disabled = !all;
  $("del-open").hidden = !picked.size;
  $("del-open").textContent = `${picked.size}건 삭제`;
}
$("rows").onchange = e => {
  const id = e.target.closest("tr").dataset.id;
  e.target.checked ? picked.add(id) : picked.delete(id);
  renderPicked();
};
$("pick-all").onchange = e => {
  picked.clear();
  if (e.target.checked) records.filter(canPick).forEach(j => picked.add(j.id));
  renderHistory(records);
};
let deleting = [];  // 확인 창을 연 순간의 목록. 그 뒤에 표가 바뀌어도 확인한 것만 지운다
$("del-open").onclick = () => {
  deleting = [...picked];
  $("del-title").textContent = `판정 ${deleting.length}건을 삭제할까요?`;
  $("del-error").textContent = $("del-pw").value = "";
  $("del").showModal();
  $("del-pw").focus();
};
$("del-cancel").onclick = () => $("del").close();
$("del-form").onsubmit = async e => {
  e.preventDefault();
  $("del-ok").disabled = true;
  $("del-error").textContent = "";
  try {
    const res = await fetch("/api/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: deleting, password: $("del-pw").value }), signal: AbortSignal.timeout(10000),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    deleting = deleting.filter(id => !data.deleted.includes(id));
    renderHistory(records.filter(j => !data.deleted.includes(j.id)));
    load();  // 누적과 빈자리를 바로 채운다
    if (data.photo_failed) $("del-error").textContent = `기록은 지웠지만 사진 ${data.photo_failed}장을 지우지 못했습니다`;
    else $("del").close();
  } catch (err) {
    console.error(err);
    $("del-error").textContent = err instanceof TypeError || err.name === "TimeoutError" ? "서버에 연결하지 못했습니다" : err.message;
  }
  $("del-ok").disabled = false;
};

// AI-G 1단계 신뢰도(confidence) 기준값을 MQTT 명령으로 수정한다
$("conf-target").innerHTML = `<option value="all">전체 은행</option>` +
  NODES.map(n => `<option value="${esc(n.cam)}">${esc(n.bank)} (${esc(n.cam)})</option>`).join("");

function renderConfCurrent() {
  $("conf-current").innerHTML = NODES.map(n => {
    const c = latestStatus[n.cam]?.conf;
    const text = typeof c === "number" && Number.isFinite(c) ? `${Math.round(c * 100)}% (${c.toFixed(2)})` : "미수신";
    return `<div><dt>${esc(n.bank)}</dt><dd>${esc(text)}</dd></div>`;
  }).join("");
}

function currentConfPct(target) {
  let val = null;
  if (target !== "all") {
    const c = latestStatus[target]?.conf;
    if (typeof c === "number" && Number.isFinite(c)) val = c;
  } else {
    for (const n of NODES) {
      const c = latestStatus[n.cam]?.conf;
      if (typeof c === "number" && Number.isFinite(c)) { val = c; break; }
    }
  }
  return Math.min(99, Math.max(1, Math.round((val ?? 0.60) * 100)));
}

function syncConfInputs(pctVal) {
  const v = Math.min(99, Math.max(1, Math.round(pctVal)));
  $("conf-range").value = String(v);
  $("conf-num").value = String(v);
  $("conf-dec").textContent = `(${(v / 100).toFixed(2)})`;
}

$("conf-open").onclick = () => {
  $("conf-error").textContent = "";
  $("conf-target").value = "all";
  renderConfCurrent();
  syncConfInputs(currentConfPct("all"));
  $("conf").showModal();
  $("conf-num").focus();
};
$("conf-target").onchange = () => syncConfInputs(currentConfPct($("conf-target").value));
$("conf-range").oninput = () => syncConfInputs(Number($("conf-range").value));
$("conf-num").oninput = () => {
  const v = Number($("conf-num").value);
  if (Number.isInteger(v) && v >= 1 && v <= 99) {
    $("conf-range").value = String(v);
    $("conf-dec").textContent = `(${(v / 100).toFixed(2)})`;
  }
};
$("conf-cancel").onclick = () => $("conf").close();
$("conf").onclick = e => { if (e.target === $("conf")) $("conf").close(); };
$("conf-form").onsubmit = async e => {
  e.preventDefault();
  const raw = Number($("conf-num").value);
  if (!Number.isInteger(raw) || raw < 1 || raw > 99) {
    $("conf-error").textContent = "신뢰도는 1~99 사이의 정수로 입력해 주세요";
    return;
  }
  const conf = Math.round(raw) / 100;
  $("conf-ok").disabled = true;
  $("conf-error").textContent = "";
  try {
    const res = await fetch("/api/conf", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target: $("conf-target").value, conf }), signal: AbortSignal.timeout(10000),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "설정을 변경하지 못했습니다");
    $("conf").close();
    load();
    setTimeout(load, 250);
  } catch (err) {
    console.error(err);
    $("conf-error").textContent = err instanceof TypeError || err.name === "TimeoutError" ? "서버에 연결하지 못했습니다" : err.message;
  } finally {
    $("conf-ok").disabled = false;
  }
};

function renderHistory(list) {
  records = list;
  const ids = new Set(list.filter(canPick).map(j => j.id));
  for (const id of picked) if (!ids.has(id)) picked.delete(id);  // 화면에서 사라진 것은 지우지 않는다
  renderPicked();
  const opened = $("snap").open && list.find(j => j.id === $("snap-img").dataset.id);
  if (opened) renderSnap(opened);  // 창을 연 사이에 판정이 끝나면 값을 바꾼다
  $("rows").innerHTML = list.map(j => {
    const g = gradeOf(j);
    return `<tr data-id="${esc(j.id)}"><td class="pick"><label><input type="checkbox" aria-label="${time(j.ts)} 판정 선택"${picked.has(j.id) ? " checked" : ""}${canPick(j) ? "" : " disabled"}></label></td><td><button type="button" title="판정 사진 보기">${time(j.ts)}</button></td><td>${esc(bankOf(j))}</td><td><span class="key" style="background:${colorOf(j)}"></span>${denomOf(j)}</td>
      <td class="n">${j.remaining_ratio == null ? "–" : pct(j.remaining_ratio)}</td><td><span class="key v-${g}"></span>${GRADE[g]}</td>
      <td class="n">${j.refund_amount == null ? "–" : won(j.refund_amount)}</td><td class="n extra">${Math.round(j.conf * 100)}%</td><td class="n extra">${inferOf(j)}</td></tr>`;
  }).join("") || `<tr><td colspan="9" class="empty">${filters().length ? "조건에 맞는 판정이 없습니다." : "아직 판정한 지폐가 없습니다."}</td></tr>`;
}

let shown = null, timer, turn = 0;
async function load() {
  const mine = ++turn;  // 필터를 바꾸면 먼저 보낸 조회의 늦은 응답은 버린다
  clearTimeout(timer);
  try {
    const query = new URLSearchParams([...filters(), ["limit", limit]]);
    const res = await fetch(`/api/summary?${query}`, { cache: "no-store", signal: AbortSignal.timeout(4000) });
    if (!res.ok) throw new Error(res.status);
    const data = await res.json(), text = query + JSON.stringify(data.db);
    if (mine !== turn) return;
    if (data.db && text !== shown) {  // 판정이나 조건이 바뀌었을 때만 다시 그린다
      for (const n of NODES) renderLane(n, data.db.latest[n.cam]);
      renderTotals(data.db.totals);
      renderHistory(data.db.history);
      renderCount(data.db.history.length, data.db.count);
      shown = text;
    }
    renderStatus(data);
  } catch (e) {
    if (mine !== turn) return;
    console.error(e);
    renderStatus(null);  // 마지막 판정은 화면에 그대로 둔다
  }
  timer = setTimeout(load, 1000);
}
for (const n of NODES) renderLane(n);
load();
