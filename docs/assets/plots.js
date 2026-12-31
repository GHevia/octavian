// Keep a direct link for browsers without the iframe Fullscreen API.
const frame = document.querySelector(".plot iframe");
if (frame && document.fullscreenEnabled) {
  const button = document.querySelector(".plot button");
  button.hidden = false;
  button.onclick = () => frame.requestFullscreen();
}
