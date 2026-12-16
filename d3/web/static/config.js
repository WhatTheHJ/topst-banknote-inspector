// 카메라 노드 목록. cam 값은 Pi의 stream.py --cam 값과 같아야 한다.
// url이 null이면 화면에 "카메라 주소 없음"으로 표시한다.
const NODES = [
  { cam: "cam1", bank: "A은행", url: "http://10.10.16.36:8080/stream.mjpg" },
  { cam: "cam2", bank: "B은행", url: "http://10.10.16.71:8081/stream.mjpg" },
];
