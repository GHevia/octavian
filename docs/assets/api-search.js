// Use the generated headings as the index so links track mkdocstrings' anchors.
const finder = document.querySelector("#api-finder");
const query = finder.querySelector("input");
const matches = finder.querySelector("#api-matches");
const statusLine = finder.querySelector("[role=status]");
const publicNames = JSON.parse(document.querySelector("#api-exports").textContent);
const symbols = Array.from(document.querySelectorAll('.doc-heading[id^="octavian."]'), heading => {
  const path = heading.id;
  const name = path.split(".").pop();
  const module = heading.closest(".doc-object").classList.contains("doc-module");
  return {path, name, module, heading, exported: publicNames[path]};
});

function rank({path, name, module, exported}, input, term) {
  if (path === input) return 0;
  const full = path.toLowerCase();
  const short = name.toLowerCase();
  const alias = exported?.toLowerCase();
  // Keep Python's case distinction (State vs state) and prefer the public
  // class over a similarly named module for unqualified searches.
  if (alias === term && (exported === input || input === term)) return 1;
  if (!module && (name === input || path.endsWith("." + input))) return 2;
  if (alias === term) return 3;
  if (short === term) return module ? 5 : 4;
  if (full.endsWith("." + term)) return 6;
  if (short.startsWith(term) || alias?.startsWith(term)) return 7;
  if (short.includes(term) || alias?.includes(term)) return 8;
  if (full.includes(term)) return 9;
  return Infinity;
}

function findSymbols() {
  const raw = query.value.trim().replace(/\(\)$/, "").replace(/\s+/g, "_");
  // Accept both public imports and the module paths emitted by mkdocstrings.
  const exactPath = symbols.some(symbol => symbol.path === raw);
  const input = exactPath ? raw : raw.replace(/^octavian\./i, "");
  const term = input.toLowerCase();
  matches.replaceChildren();
  statusLine.textContent = "";
  if (!term) return;

  const hits = symbols.map(symbol => ({symbol, score: rank(symbol, input, term)}))
    .filter(hit => Number.isFinite(hit.score))
    .sort((a, b) => a.score - b.score || a.symbol.path.localeCompare(b.symbol.path));
  statusLine.textContent = hits.length
    ? hits.length + (hits.length === 1 ? " definition" : " definitions")
    : "No matching symbol. Try a shorter name or use the site search.";
  for (const {symbol} of hits) {
    const link = document.createElement("a");
    link.href = "#" + symbol.path;
    const name = document.createElement("strong");
    name.textContent = symbol.exported || symbol.name;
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
