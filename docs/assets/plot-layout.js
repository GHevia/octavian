// Runs inside each exported Plotly document, including the full-window view.
const graph = document.querySelector(".plotly-graph-div");
if (window.Plotly && graph?.layout) {
  const compact = matchMedia("(max-width: 600px)");
  // Strengthen dashed comparison trajectories without changing their data.
  const dashed = graph.data.flatMap((trace, i) =>
    trace.line?.dash && trace.line.dash !== "solid" ? [i] : []
  );
  if (dashed.length) Plotly.restyle(graph, {"line.width": 6, opacity: 1}, dashed);

  // Fit the long chief-frame path and expose the inner turns of equatorial spirals.
  const relative = graph.data.some(t => t.name === "Chief");
  const earth = graph.data.some(t => t.type === "surface" && t.name === "Earth");
  const outline = graph.data.findIndex(t => ["Trajectory outline", "Relative trajectory"].includes(t.name));
  if (outline >= 0) Plotly.restyle(graph, {visible: false}, [outline]);
  if (relative) {
    const chief = graph.data.findIndex(t => t.name === "Chief");
    Plotly.restyle(graph, {"marker.size": 10, "marker.symbol": "circle"}, [chief]);
    Plotly.relayout(graph, {
      "legend.orientation": "h", "legend.y": -0.02,
    });
  }
  if (earth) {
    const transfer = graph.data.findIndex(t => t.name === "Transfer");
    const spiral = location.pathname.endsWith("traj_composable_low_thrust_orbit_raise.html");
    if (spiral) Plotly.restyle(graph, {"line.width": 1.35}, [transfer]);
    Plotly.relayout(graph, {
      "scene.xaxis.title.text": "ECI X (m)", "scene.yaxis.title.text": "ECI Y (m)",
      "scene.zaxis.title.text": "ECI Z (m)",
      "scene.zaxis.showticklabels": false,
    });
  }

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
    const portrait = Math.max(1, (innerHeight - 40) / innerWidth);
    if (relative) {
      Plotly.relayout(graph, {"scene.camera": {
        eye: {x: 1.5 * portrait, y: 1.15 * portrait, z: -2.3 * portrait}, up: {x: 1, y: 0, z: 0}
      }});
    } else if (earth) {
      const distance = location.pathname.endsWith("traj_leo_to_geo.html") ? 2.8 : 1.85;
      Plotly.relayout(graph, {"scene.camera": {
        eye: {x: 0, y: -0.15, z: distance * portrait}, up: {x: 0, y: 1, z: 0}
      }});
    }
    Plotly.relayout(graph, {"title.text": compact.matches ? "" : title});
    legend(!compact.matches);
  }

  toggle.onclick = () => legend(!graph.layout.showlegend);
  compact.addEventListener("change", layout);
  layout();
}
