// Use the generated headings as the index so links track mkdocstrings' anchors.
const finder = document.querySelector("#api-finder");
const query = finder.querySelector("input");
const matches = finder.querySelector("#api-matches");
const statusLine = finder.querySelector("[role=status]");
const symbols = Array.from(document.querySelectorAll('.doc-heading[id^="octavian."]'), heading => {
  const path = heading.id;
  const name = path.split(".").pop();
  const module = heading.closest(".doc-object").classList.contains("doc-module");
  return {path, name, module, heading};
});

function rank({path, name, module}, term) {
  const full = path.toLowerCase();
  const short = name.toLowerCase();
  // A class and its module often differ only by case (Phase and phase).
  if (full === term) return 0;
  if (short === term) return module ? 2 : 1;
  if (full.endsWith("." + term)) return 3;
  if (short.startsWith(term)) return 4;
  if (short.includes(term)) return 5;
  if (full.includes(term)) return 6;
  return Infinity;
}

function findSymbols() {
  const input = query.value.trim().replace(/\(\)$/, "").replace(/\s+/g, "_");
  // Accept public imports such as octavian.Phase and octavian.Mission.solve
  // as well as the full module paths emitted by mkdocstrings.
  const exactPath = symbols.some(symbol => symbol.path === input);
  const term = (exactPath ? input : input.replace(/^octavian\./i, "")).toLowerCase();
  matches.replaceChildren();
  statusLine.textContent = "";
  if (!term) return;

  const hits = symbols.map(symbol => ({symbol, score: rank(symbol, term)}))
    .filter(hit => Number.isFinite(hit.score))
    .sort((a, b) => a.score - b.score || a.symbol.path.localeCompare(b.symbol.path));
  statusLine.textContent = hits.length
    ? hits.length + (hits.length === 1 ? " definition" : " definitions")
    : "No matching symbol. Try a shorter name or use the site search.";
  for (const {symbol} of hits) {
    const link = document.createElement("a");
    link.href = "#" + symbol.path;
    const name = document.createElement("strong");
    name.textContent = symbol.name;
    const path = document.createElement("span");
    path.textContent = symbol.path;
    link.append(name, path);
    link.addEventListener("click", () => {
      symbol.heading.tabIndex = -1;
      symbol.heading.focus({preventScroll: true});
    });
    matches.append(link);
  }
  matches.scrollTop = 0;
}

finder.hidden = false;
query.addEventListener("input", findSymbols);
query.addEventListener("keydown", event => {
  if (event.key === "ArrowDown" && matches.firstChild) {
    event.preventDefault();
    matches.firstChild.focus();
  }
});
matches.addEventListener("keydown", event => {
  if (event.key === "Escape") query.focus();
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const link = event.target.closest("a");
    if (event.key === "ArrowDown") link.nextElementSibling?.focus();
    else (link.previousElementSibling || query).focus();
  }
});
finder.addEventListener("submit", event => {
  event.preventDefault();
  matches.firstChild?.click();
});
findSymbols();
