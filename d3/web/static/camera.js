// 은행별 Pi 영상 표시. 주소는 config.js에서 고친다.
{
  const CHECK_MS = 1000;    // 연결 확인 간격. 길면 Pi 프로그램 재시작 같은 짧은 끊김을 놓친다
  const TIMEOUT_MS = 4000;  // 이 시간 안에 응답이 없으면 끊긴 것으로 본다

  // MJPEG가 끊겨도 <img>에는 마지막 장이 남으므로, Pi의 첫 페이지가 응답하는지 따로 확인한다.
  // Pi가 켜진 채 카메라만 멈춘 경우는 알 수 없다.
  const probe = url => fetch(new URL("/", url), {
    mode: "no-cors", cache: "no-store", signal: AbortSignal.timeout(TIMEOUT_MS),
  }).then(() => true, () => false);

  for (const { cam, url } of NODES) {
    const img = document.querySelector(`#lane-${cam} .camera img`);
    const label = document.querySelector(`#lane-${cam} .camera p`);
    if (!url) { label.textContent = "카메라 주소 없음"; continue; }
    let up = null;
    const check = async () => {
      const ok = await probe(url);
      if (ok !== up) {
        up = ok;
        // Pi 서버는 ?가 붙은 주소에 404를 주므로, 서버로 보내지 않는 #로 새 주소를 만든다
        if (ok) img.src = `${url}#${Date.now()}`; else img.removeAttribute("src");
        label.textContent = ok ? "실시간 영상" : "영상 끊김 · 다시 연결하는 중";
      }
      setTimeout(check, CHECK_MS);
    };
    // 영상 주소가 실패하면 다음 확인 때 새로 연결한다
    img.onerror = () => { up = null; };
    check();
  }
}
