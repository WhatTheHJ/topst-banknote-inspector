// 카메라 화면 표시. AI-G가 MQTT로 보낸 화면을 대시보드 서버에서 한 장씩 받아 온다.
for (const { cam } of NODES) {
  const img = document.querySelector(`#lane-${cam} .camera img`);
  const label = document.querySelector(`#lane-${cam} .camera p`);
  let seq = "";

  const show = blob => {
    const old = img.src;
    if (blob) img.src = URL.createObjectURL(blob); else img.removeAttribute("src");
    if (old) URL.revokeObjectURL(old);
    const text = blob ? "실시간 영상" : "영상 끊김 · 기다리는 중";
    if (label.textContent !== text) label.textContent = text;
  };

  const next = async () => {
    let wait = 0;
    try {
      // 새 화면이 올 때까지 서버가 기다렸다가 답한다. 4초 동안 없으면 204
      const res = await fetch(`/api/frame/${cam}?after=${seq}`, { cache: "no-store", signal: AbortSignal.timeout(8000) });
      if (res.status === 200) {
        show(await res.blob());
        seq = res.headers.get("X-Seq");
      } else {
        show(null);
        if (res.status !== 204) wait = 1000;
      }
    } catch {
      show(null);
      wait = 1000;
    }
    setTimeout(next, wait);
  };
  next();
}
