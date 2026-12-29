const video = document.querySelector("video");
const play = document.querySelector("#play");
const error = document.querySelector("#error");
const chapters = document.querySelectorAll("#chapters button");

function start(time) {
  video.controls = true;
  play.hidden = true;
  error.hidden = true;
  video.currentTime = time;
  video.play().catch((reason) => {
    if (reason.name !== "AbortError") error.hidden = false;
  });
}

function highlight() {
  for (const [i, button] of chapters.entries()) {
    const end = chapters[i + 1]?.dataset.start ?? Infinity;
    if (video.currentTime >= button.dataset.start && video.currentTime < end)
      button.setAttribute("aria-current", "time");
    else button.removeAttribute("aria-current");
  }
}

video.controls = false;
play.hidden = false;
play.onclick = () => {
  start(0);
  video.focus();
};
for (const button of chapters)
  button.onclick = () => start(Number(button.dataset.start));
document.querySelector("#chapters").hidden = false;
video.addEventListener("timeupdate", highlight);
video.addEventListener("ended", () => {
  video.controls = false;
  play.hidden = false;
  play.firstElementChild.textContent = "Replay film";
});
