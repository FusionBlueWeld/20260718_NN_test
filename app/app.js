(() => {
  "use strict";

  const data = window.MODEL_DATA;
  if (!data || !window.Plotly) {
    document.body.innerHTML = "<p>生成データまたはPlotlyを読み込めませんでした。train_models.pyを実行してください。</p>";
    return;
  }

  const state = { stage: 0, time: 0, mode: "physics", showPoints: true, fadeLow: true };
  const el = Object.fromEntries([
    "idSlider", "idOutput", "timeSlider", "timeOutput", "timeMax", "timeMin",
    "stageLabel", "pointCount", "timeReadout", "confidenceMode", "showPoints",
    "fadeLow", "dataMse", "anchorPenalty", "sliceNote"
  ].map(id => [id, document.getElementById(id)]));

  const lo = data.inputBounds.min;
  const hi = data.inputBounds.max;
  const observedLo = data.observedBounds.min;
  const observedHi = data.observedBounds.max;
  state.time = observedLo[2];
  el.timeSlider.min = lo[2];
  el.timeSlider.max = hi[2];
  el.timeSlider.value = state.time;
  el.timeMin.textContent = format(lo[2], 1);
  el.timeMax.textContent = format(hi[2], 1);

  const gridSize = 27;
  const p1Grid = linspace(lo[0], hi[0], gridSize);
  const p2Grid = linspace(lo[1], hi[1], gridSize);
  const jetStops = [
    [0.00, [0, 0, 131]], [0.18, [0, 60, 255]], [0.38, [0, 210, 255]],
    [0.55, [108, 255, 138]], [0.72, [255, 228, 0]], [0.88, [255, 83, 0]], [1.00, [128, 0, 0]]
  ];

  function linspace(a, b, n) {
    return Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  }

  function format(value, digits = 3) {
    return Number(value).toFixed(digits).replace(/\.?0+$/, "");
  }

  function normalize(raw) {
    return raw.map((value, i) => 2 * (value - lo[i]) / (hi[i] - lo[i]) - 1);
  }

  function dense(layer, input) {
    return layer.weight.map((row, outIndex) => {
      let value = layer.bias[outIndex];
      for (let i = 0; i < row.length; i++) value += row[i] * input[i];
      return value;
    });
  }

  function networkPredict(network, input) {
    let hidden = dense(network.input, input).map(Math.tanh);
    for (const block of network.blocks) {
      const branch = dense(block.fc1, hidden).map(Math.tanh);
      const projected = dense(block.fc2, branch);
      hidden = hidden.map((value, i) => Math.tanh(value + 0.55 * projected[i]));
    }
    return dense(network.output, hidden);
  }

  function softplus(value) {
    if (value > 30) return value;
    if (value < -30) return Math.exp(value);
    return Math.log1p(Math.exp(value));
  }

  function anchor(raw) {
    const energy = (raw[0] + raw[1]) * raw[2];
    const eLo = data.energyBounds[0], eHi = data.energyBounds[1];
    const h = Math.max(0, Math.min(1, (energy - eLo) / (eHi - eLo)));
    const torque = 25 + 78 / (1 + Math.exp(-8 * (h - 0.32))) - 9 * softplus(8 * (h - 0.88)) / softplus(0.96);
    const separator = 0.35 + 2 * softplus(5 * (h - 0.28)) / softplus(3.60);
    return [torque / data.outputScales[0], separator / data.outputScales[1]];
  }

  function gpConfidence(input, stage) {
    const train = data.normalizedInputs.slice(0, stage.count);
    const k = train.map(point => {
      let d2 = 0;
      for (let i = 0; i < 3; i++) d2 += (input[i] - point[i]) ** 2;
      return Math.exp(-0.5 * d2 / (data.gp.lengthScale ** 2));
    });
    let reduction = 0;
    for (let i = 0; i < k.length; i++) {
      for (let j = 0; j < k.length; j++) reduction += k[i] * stage.gpInverse[i][j] * k[j];
    }
    const multiplier = state.mode === "physics" ? 2 : 1;
    return Math.max(0, Math.min(1, multiplier * reduction));
  }

  function predict(raw, stage, model) {
    const input = normalize(raw);
    const confidence = gpConfidence(input, stage);
    const nn = networkPredict(model.network, input);
    let scaled;
    if (state.mode === "physics") {
      const base = anchor(raw);
      scaled = base.map((value, i) => value + confidence * nn[i]);
    } else {
      scaled = nn;
    }
    return { values: scaled.map((value, i) => value * data.outputScales[i]), confidence };
  }

  function jetColor(value, min, max, alpha) {
    const t = max === min ? 0.5 : Math.max(0, Math.min(1, (value - min) / (max - min)));
    let left = jetStops[0], right = jetStops[jetStops.length - 1];
    for (let i = 1; i < jetStops.length; i++) {
      if (t <= jetStops[i][0]) { left = jetStops[i - 1]; right = jetStops[i]; break; }
    }
    const local = (t - left[0]) / Math.max(1e-8, right[0] - left[0]);
    const rgb = left[1].map((v, i) => Math.round(v + (right[1][i] - v) * local));
    return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
  }

  function makeSurface(outputIndex, stage, model) {
    const x = [], y = [], z = [], values = [], confidence = [];
    for (let j = 0; j < gridSize; j++) {
      for (let i = 0; i < gridSize; i++) {
        const raw = [p1Grid[i], p2Grid[j], state.time];
        const result = predict(raw, stage, model);
        x.push(raw[0]); y.push(raw[1]); z.push(raw[2]);
        values.push(result.values[outputIndex]); confidence.push(result.confidence);
      }
    }
    const allObservedValues = data.rows.map(row => outputIndex === 0 ? row.T : row.S);
    const colorMin = Math.min(...allObservedValues);
    const colorMax = Math.max(...allObservedValues);
    const faces = { i: [], j: [], k: [], colors: [] };
    for (let row = 0; row < gridSize - 1; row++) {
      for (let col = 0; col < gridSize - 1; col++) {
        const a = row * gridSize + col;
        const b = a + 1;
        const c = a + gridSize;
        const d = c + 1;
        [[a,b,d], [a,d,c]].forEach(face => {
          const meanValue = face.reduce((sum, index) => sum + values[index], 0) / 3;
          const meanConfidence = face.reduce((sum, index) => sum + confidence[index], 0) / 3;
          const alpha = state.fadeLow ? 0.015 + 0.965 * Math.pow(meanConfidence, 1.35) : 0.92;
          faces.i.push(face[0]); faces.j.push(face[1]); faces.k.push(face[2]);
          faces.colors.push(jetColor(meanValue, colorMin, colorMax, alpha));
        });
      }
    }
    return {
      mesh: {
        type: "mesh3d", x, y, z, i: faces.i, j: faces.j, k: faces.k,
        facecolor: faces.colors, flatshading: false, hoverinfo: "skip", name: "予測断面",
        lighting: { ambient: 0.92, diffuse: 0.25, specular: 0.05 },
      },
      colorMin, colorMax, values, confidence
    };
  }

  function pointTrace(outputIndex, stage, learned) {
    const rows = learned ? data.rows.slice(0, stage.count) : data.rows.slice(stage.count);
    const values = rows.map(row => outputIndex === 0 ? row.T : row.S);
    return {
      type: "scatter3d", mode: "markers",
      x: rows.map(row => row.p1), y: rows.map(row => row.p2), z: rows.map(row => row.t),
      text: rows.map(row => `ID ${row.id}<br>${outputIndex === 0 ? "T" : "S"}: ${outputIndex === 0 ? row.T : row.S}`),
      hovertemplate: "%{text}<br>p1=%{x}<br>p2=%{y}<br>t=%{z}<extra></extra>",
      marker: learned ? {
        size: 5, color: values, colorscale: "Jet", cmin: Math.min(...data.rows.map(r => outputIndex === 0 ? r.T : r.S)),
        cmax: Math.max(...data.rows.map(r => outputIndex === 0 ? r.T : r.S)), line: { color: "#ffffff", width: 1 }, opacity: 1,
        colorbar: { title: outputIndex === 0 ? "T" : "S", thickness: 10, len: .58, x: 1.02 }
      } : { size: 3, color: "rgba(110,120,123,.32)", symbol: "circle-open", line: { color: "#7c8789", width: 1 } },
      name: learned ? "学習済み" : "未学習"
    };
  }

  function layout(title) {
    const commonAxis = { showbackground: true, backgroundcolor: "#f5f4ee", gridcolor: "#d5d8d3", zerolinecolor: "#c2c7c2" };
    return {
      margin: { l: 0, r: 20, t: 8, b: 0 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      showlegend: false, uirevision: "preserve-camera", hoverlabel: { font: { family: "Segoe UI" } },
      scene: {
        xaxis: { ...commonAxis, title: "p1 / コア" }, yaxis: { ...commonAxis, title: "p2 / リング" },
        zaxis: { ...commonAxis, title: "t / 照射時間", range: [lo[2], hi[2]] },
        camera: { eye: { x: 1.45, y: 1.55, z: 1.05 } }, aspectmode: "manual", aspectratio: { x: 1, y: 1, z: .72 }
      },
      title: { text: title, font: { size: 1, color: "rgba(0,0,0,0)" } }
    };
  }

  function render() {
    const stage = data.stages[state.stage];
    const model = stage.modes[state.mode];
    const torque = makeSurface(0, stage, model);
    const heat = makeSurface(1, stage, model);
    const torqueTraces = [torque.mesh];
    const heatTraces = [heat.mesh];
    if (state.showPoints) {
      torqueTraces.push(pointTrace(0, stage, false), pointTrace(0, stage, true));
      heatTraces.push(pointTrace(1, stage, false), pointTrace(1, stage, true));
    }
    const config = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["select2d", "lasso2d"] };
    Plotly.react("torquePlot", torqueTraces, layout("トルク強度"), config);
    Plotly.react("heatPlot", heatTraces, layout("セパ熱"), config);

    el.idOutput.value = state.stage;
    el.timeOutput.value = format(state.time, 1);
    el.stageLabel.textContent = `ID 0 — ${state.stage}`;
    el.pointCount.textContent = `${stage.count} / 24`;
    el.timeReadout.textContent = format(state.time, 1);
    el.confidenceMode.textContent = state.mode === "physics" ? "GP SUPPORT × 2" : "GP SUPPORT × 1";
    el.dataMse.textContent = model.metrics.dataMseScaled.toExponential(2);
    el.anchorPenalty.textContent = state.mode === "physics" ? model.metrics.anchorPenalty.toExponential(2) : "—";
    const meanConfidence = torque.confidence.reduce((a,b) => a+b, 0) / torque.confidence.length;
    el.sliceNote.textContent = `t=${format(state.time, 1)} の水平断面。現在の断面平均信頼度は ${format(meanConfidence * 100, 1)}%。ID 0〜${state.stage} のデータだけを学習に使用しています。`;
  }

  let frame = null;
  function scheduleRender() {
    if (frame) cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => { frame = null; render(); });
  }

  el.idSlider.addEventListener("input", event => { state.stage = Number(event.target.value); scheduleRender(); });
  el.timeSlider.addEventListener("input", event => { state.time = Number(event.target.value); scheduleRender(); });
  el.showPoints.addEventListener("change", event => { state.showPoints = event.target.checked; render(); });
  el.fadeLow.addEventListener("change", event => { state.fadeLow = event.target.checked; render(); });
  document.querySelectorAll("[data-mode]").forEach(button => {
    button.addEventListener("click", () => {
      state.mode = button.dataset.mode;
      document.querySelectorAll("[data-mode]").forEach(item => item.classList.toggle("active", item === button));
      render();
    });
  });

  render();
})();
