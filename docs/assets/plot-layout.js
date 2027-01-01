// Only published exports load this file. The original numerical arrays stay intact.
const graph = document.querySelector(".plotly-graph-div");
if (window.Plotly && graph?.layout) {
  const has = name => graph.data.some(t => t.name === name);
  const earth = graph.data.some(t => t.type === "surface" && t.name === "Earth");
  const relative = has("Chief");
  const compact = matchMedia("(max-width: 600px), (max-height: 400px)");
  const dark = "#090a0c";
  const style = {
    paper_bgcolor: dark, plot_bgcolor: dark,
    font: {family: "system-ui, sans-serif", color: "#dce2eb", size: 12},
    "title.text": "", autosize: true,
    "legend.orientation": "h", "legend.y": -0.04, "legend.x": 0,
    "legend.font.size": 11, "legend.bgcolor": dark,
    margin: graph.layout.scene ? {l: 0, r: 0, t: 38, b: 0} : {l: 64, r: 12, t: 42, b: 55}
  };
  if (graph.layout.scene) {
    style["scene.bgcolor"] = dark;
    style["scene.aspectmode"] = "data";
    for (const axis of "xyz") {
      const key = "scene." + axis + "axis.";
      style[key + "backgroundcolor"] = dark;
      style[key + "gridcolor"] = "#292d35";
      style[key + "zerolinecolor"] = "#47505c";
      style[key + "nticks"] = 4;
      if (earth) style[key + "title.text"] = "ECI " + axis.toUpperCase() + " (m)";
    }
    if (earth || has("L1")) style["scene.zaxis.visible"] = false;
    // A flat synodic solution has zero Z extent. Give Plotly a finite depth
    // in canonical distance units to keep the family visible.
    if (has("L1")) {
      const depth = 0.2;
      style["scene.zaxis.range"] = [-depth, depth];
    }
  } else {
    style["xaxis.gridcolor"] = style["yaxis.gridcolor"] = "#292d35";
  }

  const lines = graph.data.filter(t => t.mode === "lines");
  const colors = {rendezvous: "#64e2fa", departure_burn: "#ffbc65", arrival_burn: "#66e3ae",
    coast: "#64e2fa", initial_coast: "#ffbc65", transfer_1: "#64e2fa", transfer_2: "#66e3ae",
    "Relative trajectory": "#64e2fa"};
  graph.data.forEach((t, i) => {
    if (t.mode !== "lines") return;
    if (t.name === "Trajectory outline" || (t.name === "Relative trajectory" && lines.length > 1)) {
      Plotly.restyle(graph, {visible: false}, [i]);
    }
    if (graph.layout.scene && t.line?.dash === "dash") {
      Plotly.restyle(graph, {"line.width": 5, opacity: 1}, [i]);
    }
    if (colors[t.name]) Plotly.restyle(graph, {"line.color": colors[t.name]}, [i]);
    if (t.name === "Transfer" && location.pathname.includes("low_thrust")) {
      Plotly.restyle(graph, {"line.width": 1.35}, [i]);
    }
  });

  const toggle = document.createElement("button");
  toggle.style.cssText = "position:fixed;top:32px;left:5px;padding:5px 9px;background:#13161b;color:#e8eaef;border:1px solid #47505c;cursor:pointer";
  document.body.append(toggle);
  function layout(legend = !compact.matches) {
    toggle.hidden = !compact.matches;
    toggle.textContent = legend ? "Hide legend" : "Show legend";
    style.showlegend = legend;
    let scale = Math.max(1, (innerHeight - 40) / innerWidth);
    if (compact.matches) scale *= 1.1;
    if (relative) {
      // Long in-track excursions need more standoff than the safety ellipses.
      if (has("transfer_1")) scale *= 1.9;
      if (lines.length === 1) scale *= 2.2;
      style["scene.camera"] = {
        eye: {x: 1.5 * scale, y: 1.15 * scale, z: -2.3 * scale}, up: {x: 1, y: 0, z: 0}
      };
    } else if (earth || has("L1")) {
      const distance = has("L1") ? 2.55 :
        location.pathname.includes("leo_to_geo") ? 2.8 : 1.95;
      style["scene.camera"] = {
        eye: {x: 0, y: -0.15, z: distance * scale}, up: {x: 0, y: 1, z: 0}
      };
    }
    Plotly.relayout(graph, {...style});
  }
  toggle.onclick = () => layout(!graph.layout.showlegend);
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => layout(), 120);
  });
  layout();
}
