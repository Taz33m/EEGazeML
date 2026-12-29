// Plot the actual samples returned by the local API. Chart scales and hover
// lookups share the same transforms, including at fractional device pixel ratios.
const channelSets = {
  Left: ["Fp1", "F3", "C3", "P3", "O1"],
  Right: ["Fp2", "F4", "C4", "P4", "O2"],
  "Central & refs": ["Fz", "Cz", "Pz", "A1", "A2"],
  Temporal: ["F7", "F8", "T3", "T4", "T5", "T6"],
};

function frame(root) {
  const canvas = root.querySelector("canvas");
  const { width, height } = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px -apple-system, BlinkMacSystemFont, Arial, sans-serif";
  ctx.textBaseline = "middle";
  const label = (text, x, y, align = "center", color = "#666") => {
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  };
  const line = (x1, y1, x2, y2, color = "#ebebeb") => {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();
  };
  const tip = root.querySelector("output");
  tip.hidden = true;
  const hover = (point, top, bottom, text) => {
    line(point, top, point, bottom, "#7b7b7b");
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(width - tip.offsetWidth, point + 8)) + "px";
    tip.style.top = top + "px";
  };
  return { ctx, width, height, label, line, hover };
}

export function drawTraces(root, report, recording, group, start, seconds, pointer) {
  const chart = frame(root);
  if (!chart) return;
  const { ctx, width, height, label, line, hover } = chart;
  const fs = report.sample_rate_hz;
  const names = channelSets[group];
  const traces = names.map(name => recording.traces_uv[report.channels.indexOf(name)]
    .slice(start * fs, (start + seconds) * fs));
  const left = 32, right = width - 18, bottom = height - 27;
  const step = bottom / traces.length;
  const max = Math.max(30, ...traces.flat().map(Math.abs));
  const scale = step * 0.49 / max;
  const x = i => left + (right - left) * i / (seconds * fs);
  const ticks = width > 525 ? 8 : 4;
  for (let i = 0; i <= ticks; i++) {
    const t = seconds * i / ticks;
    line(x(t * fs), 0, x(t * fs), bottom);
    label((start + t) + " s", x(t * fs), height - 8);
  }
  traces.forEach((samples, row) => {
    const y = step * (row + 0.5);
    label(names[row], 0, y, "left", "#343434");
    line(left, y, right, y);
    ctx.beginPath();
    samples.forEach((value, i) => ctx.lineTo(x(i), y - value * scale));
    ctx.strokeStyle = "#181818";
    ctx.lineWidth = 1.2;
    ctx.lineJoin = "round";
    ctx.stroke();
  });
  const bar = width - 5;
  line(bar, 2, bar, 2 + scale * 50, "#555");
  line(bar - 3, 2, bar + 3, 2, "#555");
  line(bar - 3, 2 + scale * 50, bar + 3, 2 + scale * 50, "#555");
  ctx.save();
  ctx.translate(bar, 10 + scale * 50);
  ctx.rotate(Math.PI / 2);
  label("50 µV", 0, 0, "left");
  ctx.restore();
  if (pointer >= left && pointer <= right) {
    const i = Math.min(traces[0].length - 1, Math.round((pointer - left) / (right - left) * seconds * fs));
    const values = names.map((name, row) => name + "   " + traces[row][i].toFixed(1) + " µV");
    hover(x(i), 0, bottom, [(start + i / fs).toFixed(3) + " s", ...values].join("\n"));
  }
}

export function drawSpectrum(root, report, data, pointer) {
  const chart = frame(root);
  if (!chart) return;
  const { ctx, width, height, label, line, hover } = chart;
  const curves = report.labels.map(k => data.recordings[k].mean_psd);
  const left = 28, right = width - 20, top = 30, bottom = height - 25;
  const max = Math.ceil(Math.max(...curves.flat()) / 4) * 4;
  const x = f => left + (right - left) * f / 45;
  const y = p => bottom - p / max * (bottom - top);
  Object.entries(report.bands_hz).forEach(([name, [a, b]], i) => {
    if (i % 2 === 0) {
      ctx.fillStyle = "#f6f6f7";
      ctx.fillRect(x(a), top, x(b) - x(a), bottom - top);
    }
    label(width > 545 ? name : "δθαβγ"[i], x((a + b) / 2), 11);
  });
  for (let i = 0; i <= 4; i++) {
    const p = i * max / 4;
    line(left, y(p), right, y(p));
    label(p, left - 6, y(p), "right");
  }
  for (let f = 0; f <= 45; f += 5) {
    if (width < 400 && f !== 45 && (f % 10 !== 0 || f === 40)) continue;
    label(f + (f === 45 ? " Hz" : ""), x(f), height - 7);
  }
  curves.forEach((values, i) => {
    ctx.beginPath();
    values.forEach((p, j) => ctx.lineTo(x(data.frequencies[j]), y(p)));
    ctx.strokeStyle = i === 0 ? "#111" : "#737373";
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.setLineDash(i === 0 ? [] : [5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (i === 0) {
      ctx.lineTo(x(data.frequencies.at(-1)), bottom);
      ctx.lineTo(x(data.frequencies[0]), bottom);
      ctx.fillStyle = "#0000000d";
      ctx.fill();
    }
  });
  if (pointer >= left && pointer <= right) {
    const index = data.frequencies.reduce((closest, f, i) =>
      Math.abs(pointer - x(f)) < Math.abs(pointer - x(data.frequencies[closest])) ? i : closest, 0);
    const freq = data.frequencies[index];
    hover(x(freq), top, bottom, freq + " Hz · µV²/Hz\nBaseline   " +
      curves[0][index].toFixed(2) + "\nArithmetic   " + curves[1][index].toFixed(2));
  }
}

// Schematic positions only. Preserve measured channel values with no interpolation.
const positions = {
  Fp1: [94, 42], Fp2: [186, 42],
  F7: [51, 84], F3: [95, 84], Fz: [140, 84], F4: [185, 84], F8: [229, 84],
  A1: [16, 130], T3: [52, 130], C3: [96, 130], Cz: [140, 130],
  C4: [184, 130], T4: [228, 130], A2: [264, 130],
  T5: [51, 176], P3: [95, 176], Pz: [140, 176], P4: [185, 176], T6: [229, 176],
  O1: [94, 218], O2: [186, 218],
};

function svg(name, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

export function drawMap(root, names, powers, max, selected, select) {
  const chart = svg("svg", { viewBox: "0 0 280 260", role: "img", "aria-label": "Simulated channel power" });
  chart.append(svg("path", {
    d: "M128 15 L140 3 L152 15 A116 116 0 1 1 128 15Z",
    stroke: "#c4c4c4", fill: "#fafafa",
  }));
  names.forEach((name, i) => {
    const [cx, cy] = positions[name];
    const grey = Math.round(239 - 215 * powers[i] / max);
    const circle = svg("circle", {
      cx, cy, r: 14, fill: "rgb(" + [grey, grey, grey].join(",") + ")",
    });
    circle.onclick = () => select(name);
    const text = svg("text", {
      x: cx, y: cy, fill: grey > 119 ? "#111" : "white",
      "text-anchor": "middle", "dominant-baseline": "central",
    });
    text.textContent = name;
    chart.append(circle, text);
    if (name === selected) {
      chart.append(svg("circle", { cx, cy, r: 16.5, stroke: "#181818", fill: "none", "stroke-width": 1.5 }));
    }
  });
  root.replaceChildren(chart);
}
