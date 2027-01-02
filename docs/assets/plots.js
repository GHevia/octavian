const filters = document.querySelector(".filters");
if (filters) {
  // Keep incoming links to sections of the original index working.
  const sections = ["example-capability-index", "choose-an-api", "quick-missions",
    "earth-centered-composable-missions", "finite-and-low-thrust",
    "relative-motion-composable-missions", "cislunar-composable-missions",
    "configuration-and-output", "spherical-harmonic-gravity"];
  function redirectIndexSection() {
    if (sections.includes(location.hash.slice(1))) {
      location.replace("capabilities/" + location.hash);
    }
  }
  window.addEventListener("hashchange", redirectIndexSection);
  redirectIndexSection();
  filters.hidden = false;
  const buttons = filters.querySelectorAll("button");
  const select = document.createElement("select");
  select.setAttribute("aria-label", "Filter examples");
  select.onchange = () => buttons[select.selectedIndex].click();
  filters.append(select);
  for (const button of buttons) {
    select.add(new Option(button.textContent, button.dataset.filter));
    button.onclick = () => {
      const key = button.dataset.filter;
      select.value = key;
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
      for (const card of document.querySelectorAll(".missions a")) {
        card.hidden = key !== "all" && !card.dataset.categories.split(" ").includes(key);
      }
    };
  }
}

const frame = document.querySelector(".plot iframe");
if (frame) {
  const preview = document.querySelector(".projection");
  const toggle = document.querySelector(".interactive");
  const fullscreen = document.querySelector(".fullscreen");
  toggle.hidden = false;
  toggle.onclick = () => {
    frame.hidden = !frame.hidden;
    preview.hidden = !frame.hidden;
    fullscreen.hidden = frame.hidden || !document.fullscreenEnabled;
    toggle.textContent = frame.hidden ? "Load interactive plot" : "Show static plot";
    if (frame.hidden) frame.removeAttribute("src");
    else frame.src = frame.dataset.src;
  };
  fullscreen.onclick = () => frame.requestFullscreen();
}
