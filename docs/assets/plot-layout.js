// Runs inside each exported Plotly document, including the full-window view.
const graph = document.querySelector(".plotly-graph-div");
if (window.Plotly && graph?.layout) {
  const compact = matchMedia("(max-width: 600px)");
  const title = graph.layout.title.text;
  const toggle = document.createElement("button");
  toggle.style.cssText = "position:fixed;top:5px;left:5px;padding:6px 12px";
  document.body.append(toggle);

  function legend(visible) {
    toggle.textContent = visible ? "Hide legend" : "Show legend";
    Plotly.relayout(graph, {showlegend: visible});
  }

  function layout() {
    toggle.hidden = !compact.matches;
    Plotly.relayout(graph, {"title.text": compact.matches ? "" : title});
    legend(!compact.matches);
  }

  toggle.onclick = () => legend(!graph.layout.showlegend);
  compact.addEventListener("change", layout);
  layout();
}
