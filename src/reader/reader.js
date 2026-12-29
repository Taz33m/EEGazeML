"use strict";

const report = JSON.parse($("data").textContent);
const { predictions: rows, channels, feature_names: bands, labels, pairs } = report;
const samples = new DataView(
  Uint8Array.from(atob($("samples").textContent), (c) => c.charCodeAt(0)).buffer,
);
const hz = samples.getUint16(6, true),
  length = samples.getUint16(8, true),
  units = samples.getUint16(10, true);
const title = (name) => name[0].toUpperCase() + name.slice(1);
const pct = (f, n = 2) => (100 * f).toFixed(n) + "%";
const signed = (n) => (n < 0 ? "−" : "+") + Math.abs(n).toFixed(3);
const score = (row) => pct(row.task_score);
const correct = (row) => row.prediction === row.condition;
const ids = Object.keys(report.folds).sort();
const cases = ids.map((id, i) => ({ id, b: rows[i * 2], a: rows[i * 2 + 1] }));
const link = (row) => "#record/" + row.subject_id + "/" + row.condition;
const decision = (row) => +(row.task_score > Number($("cutoff").value) / 100);
const count = rows.filter(correct).length;
let selected = rows[1];
let geometry;
let allPoints = [];
const pairFor = (row) => cases[Number(row.subject_id)];
const defaultCaption =
  "The model ranked arithmetic higher in " +
  pairs.ordered +
  " of 36 pairs. It classified both recordings correctly in just " +
  pairs.both +
  " pairs.";

function download(id, content, type) {
  $(id).href = URL.createObjectURL(new Blob([content], { type }));
}
function exportTable() {
  const header = [
    "subject",
    "recording",
    "prediction",
    "arithmetic_score",
    "correct",
    ...bands.map((b) => b + "_uV2"),
    ...bands.map((b) => b + "_log_odds"),
    "source",
    "license",
  ];
  const values = rows.map((r) => [
    r.subject_id,
    r.condition,
    r.prediction,
    r.task_score,
    correct(r),
    ...bands.map((b) => r.power[b]),
    ...bands.map((b) => r.contributions[b]),
    "Zyma et al. EEGMat 1.0.0 https://physionet.org/content/eegmat/1.0.0/",
    "https://opendatacommons.org/licenses/by/1-0/",
  ]);
  download("csv", [header, ...values].map((row) => row.join(",")).join("\r\n") + "\r\n", "text/csv");
  download("report", $("data").textContent, "application/json");
}

function tableRow(table, cells, heading = false) {
  const tr = table.insertRow();
  for (const content of cells) {
    const cell = document.createElement(heading ? "th" : "td");
    if (content instanceof Node) cell.append(content);
    else cell.textContent = content;
    tr.append(cell);
  }
  return tr;
}
function openRow(row, text) {
  const a = document.createElement("a");
  a.textContent = text;
  a.href = link(row);
  a.setAttribute("aria-label", "Subject " + row.subject_id + ", " + title(row.condition));
  return a;
}
function renderCase() {
  const { a, b } = pairFor(selected);
  const id = selected.subject_id;
  $("record-link").href = link(selected);
  $("number").textContent = $("subject").value = id;
  document.querySelectorAll('[name="condition"]').forEach((el) => {
    el.checked = el.value === selected.condition;
  });
  $("pair").replaceChildren();
  for (const r of [b, a]) {
    const tr = tableRow($("pair"), [
      openRow(r, title(r.condition)),
      score(r),
      title(r.prediction),
      correct(r) ? "Yes" : "No",
    ]);
    if (r === selected) tr.setAttribute("aria-current", "true");
  }
  const both = a.prediction === b.prediction;
  const change = (a.task_score - b.task_score) * 100;
  const comparison =
    "The task score " +
    (change > 0 ? "rose" : "fell") +
    " by " +
    Math.abs(change).toFixed(2) +
    " points. ";
  $("case-note").textContent =
    comparison +
    (both
      ? "Both recordings were classified as " + a.prediction + "."
      : correct(a)
        ? "Both predictions were correct."
        : "The predictions were reversed.");
  $("share").textContent = "Copy link";
  $("error").disabled = false;
  renderMeasurements();
  scatter();
  spectrum();
  draw();
}

function renderMeasurements() {
  const r = selected,
    fold = report.folds[r.subject_id];
  $("calculation").textContent = "Subject " + r.subject_id + " / " + title(r.condition) + " / 60 s";
  $("measurements").replaceChildren();
  $("training").replaceChildren();
  const max = Math.max(...Object.values(r.contributions).map(Math.abs));
  let total = fold.intercept;
  bands.forEach((name, i) => {
    const power = Math.log10(r.power[name]);
    const mean = fold.mean_log10_power[i],
      sd = fold.scale_log10_power[i];
    const contribution = r.contributions[name];
    const bar = document.createElement("span"),
      value = document.createElement("i");
    bar.className = "bar";
    value.style.width = (50 * Math.abs(contribution)) / max + "%";
    value.style[contribution >= 0 ? "left" : "right"] = "50%";
    bar.append(value);
    const [lo, hi] = report.bands_hz[name];
    tableRow($("measurements"), [
      title(name) + " " + lo + "–" + hi + " Hz",
      r.power[name].toFixed(2),
      signed((power - mean) / sd),
      signed(fold.coefficients[i]),
      bar,
      signed(contribution),
    ]);
    tableRow($("training"), [title(name), power.toFixed(4), mean.toFixed(4), sd.toFixed(4)]);
    total += contribution;
  });
  $("equation").textContent =
    "Intercept " +
    signed(fold.intercept) +
    " plus five contributions = " +
    signed(total) +
    " log odds. Arithmetic score = " +
    score(r) +
    ".";
  $("windows").replaceChildren();
  tableRow(
    $("windows"),
    ["Band", ...r.windows.map((_, i) => i * 10 + "–" + (i + 1) * 10 + " s")],
    true,
  );
  for (const band of bands)
    tableRow($("windows"), [title(band), ...r.windows.map((w) => w[band].toFixed(2))]);
  $("per-channel").replaceChildren();
  tableRow($("per-channel"), ["Electrode", ...bands.map(title)], true);
  channels.forEach((name, i) =>
    tableRow($("per-channel"), [name, ...bands.map((b) => r.band_power[b][i].toFixed(2))]),
  );
}

// Preview only. The original full-minute features are used for every decision.
function uv(row, electrode, index) {
  return (
    samples.getInt16(12 + 2 * ((row * channels.length + electrode) * length + index), true) / units
  );
}
function draw(pointer) {
  const canvas = $("trace");
  const { width: w, height: h } = canvas.getBoundingClientRect();
  if (w <= 0 || h <= 0) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px Arial, sans-serif";
  ctx.textBaseline = "middle";
  const all = $("channel").value === "all";
  const lanes = all ? channels.map((_, i) => i) : [Number($("channel").value)];
  const row = rows.indexOf(selected);
  const overlay = $("overlay").checked,
    seconds = Number($("zoom").value);
  const start = Math.round(Number($("time").value) * hz);
  const visible = seconds * hz,
    left = 31,
    right = w - 17;
  // Keep the two recordings on a common scale, including unusually large excursions.
  const peak = (channel) => {
    let max = 0;
    for (let i = 0; i < length; i++)
      max = Math.max(max, Math.abs(uv(row, channel, i)), Math.abs(uv(row ^ 1, channel, i)));
    return max;
  };
  const span = all ? 62 : 2.15 * Math.max(35, peak(lanes[0]));
  const leading = Math.max(0, peak(lanes[0]) / span - 0.5);
  const trailing = Math.max(0, peak(lanes[lanes.length - 1]) / span - 0.5);
  const step = (h - 29) / (lanes.length + leading + trailing);
  const x = (i) => left + ((right - left) * i) / visible;
  const laneY = (i) => 4 + step * (leading + i + 0.5);
  const laneAt = (y) => Math.max(0, Math.min(lanes.length - 1, Math.floor((y - 4) / step - leading)));
  const picked = pointer ? laneAt(pointer.y) : -1;
  geometry = { lanes, laneAt };
  function line(ax, ay, bx, by, color) {
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.lineWidth = 1;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.textAlign = "center";
  const ticks = w < 520 ? 4 : 8;
  for (let n = 0; n <= ticks; n++) {
    const xx = x((visible * n) / ticks);
    line(xx, 0, xx, h - 22, n === 0 || n === ticks ? "#aaa" : "#dedede");
    ctx.fillText(+(start / hz + (seconds * n) / ticks).toFixed(3) + "s", xx, h - 10);
  }
  const scale = step / span;
  lanes.forEach((channel, i) => {
    const y = laneY(i);
    line(left, y, right, y, picked === i ? "#888" : "#eee");
    ctx.textAlign = "left";
    ctx.fillText(channels[channel], 0, y);
    for (const idx of overlay ? [row ^ 1, row] : [row]) {
      ctx.beginPath();
      for (let j = 0; j < visible; j++) {
        const dy = uv(idx, channel, start + j) * scale;
        if (!j) ctx.moveTo(x(j), y - dy);
        else ctx.lineTo(x(j), y - dy);
      }
      ctx.strokeStyle = idx === row ? "#000" : "#aaa";
      ctx.lineWidth = all ? 0.94 : 1.25;
      ctx.stroke();
    }
  });
  const calibration = all ? 25 : 50;
  line(w - 7, 6, w - 7, 6 + calibration * scale, "black");
  line(w - 11, 6, w - 3, 6, "black");
  line(w - 11, 6 + calibration * scale, w - 3, 6 + calibration * scale, "black");
  $("readout").hidden = true;
  if (pointer && pointer.x >= left && pointer.x <= right) {
    const n = Math.min(visible - 1, Math.round((visible * (pointer.x - left)) / (right - left)));
    const channel = lanes[picked],
      index = start + n;
    line(x(n), 0, x(n), h - 21, "black");
    let txt =
      channels[channel] +
      "  " +
      (index / hz).toFixed(3) +
      " s    " +
      uv(row, channel, index).toFixed(1) +
      " µV";
    if (overlay) txt += "  /  " + uv(row ^ 1, channel, index).toFixed(1) + " µV";
    tooltip($("readout"), txt, pointer.x, pointer.y);
  }
  if (!pointer)
    $("trace-note").textContent =
      (overlay
        ? title(selected.condition) +
          " in black, " +
          (selected.condition === "baseline" ? "arithmetic" : "baseline") +
          " in gray. "
        : "") +
      "8 s preview at 125 Hz. Scale bar = " +
      calibration +
      " µV. " +
      (all ? "Select a trace to enlarge it." : "Select the trace to see all channels.");
}
function tooltip(output, text, x, y) {
  output.hidden = false;
  output.textContent = text;
  output.style.left =
    Math.max(0, Math.min(output.parentElement.clientWidth - output.offsetWidth, x + 9)) + "px";
  output.style.top = (y > 45 ? y - output.offsetHeight - 6 : y + 10) + "px";
}
function tracePointer(event) {
  const rect = $("trace").getBoundingClientRect();
  return { x: event.clientX - rect.left, y: event.clientY - rect.top };
}
$("trace").onpointermove = (e) => draw(tracePointer(e));
$("trace").onpointerleave = () => draw();
$("trace").onclick = (event) => {
  const { lanes, laneAt } = geometry;
  $("channel").value = lanes.length > 1 ? String(lanes[laneAt(tracePointer(event).y)]) : "all";
  draw();
};
new ResizeObserver(() => draw()).observe($("trace"));
$("overlay").onchange = $("time").oninput = $("channel").onchange = () => draw();
$("zoom").onchange = () => {
  $("time").max = 8 - Number($("zoom").value);
  $("time").disabled = Number($("time").max) === 0;
  draw();
};

function plotCoords(svg, event) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(
    svg.getScreenCTM().inverse(),
  );
  const rect = svg.parentElement.getBoundingClientRect();
  return { x: point.x, y: point.y, px: event.clientX - rect.left, py: event.clientY - rect.top };
}
function svgLine(x1, y1, x2, y2, style = "") {
  return (
    '<line x1="' +
    x1 +
    '" x2="' +
    x2 +
    '" y1="' +
    y1 +
    '" y2="' +
    y2 +
    '" stroke="black" ' +
    style +
    "/>"
  );
}
function svgText(x, y, text, anchor = "middle") {
  return '<text x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + text + "</text>";
}
function scatter() {
  const svg = $("scatter").querySelector("svg");
  const x = (f) => 53 + 278 * f,
    y = (f) => 226 - 212 * f;
  let inner = svgLine(x(0), y(0), x(1), y(0)) + svgLine(x(0), y(0), x(0), y(1));
  inner += svgLine(x(0), y(0), x(1), y(1), 'stroke-width=".8"');
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    inner += svgText(x(f), 244, pct(f, 0)) + svgText(47, y(f) + 4, pct(f, 0), "end");
    if (f === 0) continue;
    const pattern = f === 0.5 ? 'stroke-dasharray="5 4"' : 'stroke-opacity=".15"';
    inner += svgLine(x(f), y(0), x(f), y(1), pattern) + svgLine(x(0), y(f), x(1), y(f), pattern);
  }
  inner +=
    svgText(x(0.5), 265, "Task score at baseline") +
    '<text transform="translate(11 120) rotate(-90)" text-anchor="middle">Task score during arithmetic</text>';
  allPoints = cases.map((p) => ({ ...p, x: x(p.b.task_score), y: y(p.a.task_score) }));
  for (const pt of allPoints) {
    inner += '<circle cx="' + pt.x + '" cy="' + pt.y + '" r="3.2"/>';
    if (pt.id === selected.subject_id) {
      inner +=
        '<circle cx="' +
        pt.x +
        '" cy="' +
        pt.y +
        '" r="7.1" stroke="black" stroke-width="1.7" fill="none"/>';
      inner += svgText(pt.x + (pt.x > 299 ? -12 : 12), pt.y - 7, pt.id, pt.x > 299 ? "end" : "start");
    }
  }
  svg.innerHTML = inner;
  function nearest(event) {
    const p = plotCoords(svg, event);
    let distance = 18,
      best;
    for (const pt of allPoints) {
      const d = Math.hypot(pt.x - p.x, pt.y - p.y);
      if (d < distance) {
        best = pt;
        distance = d;
      }
    }
    return [best, p];
  }
  const out = $("scatter").querySelector("output");
  out.hidden = true;
  svg.onpointermove = (event) => {
    const [pt, p] = nearest(event);
    if (!pt) {
      out.hidden = true;
      return;
    }
    tooltip(out, pt.id + "   " + score(pt.b) + " → " + score(pt.a), p.px, p.py);
  };
  svg.onpointerleave = () => {
    out.hidden = true;
  };
  svg.onclick = (event) => {
    const [pt] = nearest(event);
    if (pt) changeCase(pt.id);
  };
}
function spectrum() {
  const { b, a } = pairFor(selected);
  const svg = $("spectrum").querySelector("svg");
  const limit = Math.ceil(Math.max(...b.mean_psd, ...a.mean_psd) / 4) * 4;
  const x = (f) => 30 + (329 * f) / 45,
    y = (power) => 155 - (125 * power) / limit;
  let inner = "";
  for (let i = 0; i <= 4; i++) {
    const v = (limit * i) / 4;
    inner += svgLine(x(0), y(v), x(45), y(v), 'stroke-opacity=".2"') + svgText(26, y(v) + 4, v, "end");
  }
  for (const [i, band] of bands.entries()) {
    const [lo, hi] = report.bands_hz[band];
    inner += svgText(x((lo + hi) / 2), 16, "δθαβγ"[i]);
    inner += svgLine(x(lo), 24, x(lo), 155, 'stroke-opacity=".18"');
  }
  for (let f = 0; f <= 45; f += 5) inner += svgText(x(f), 173, f);
  for (const r of [b, a]) {
    const points = r.mean_psd.map((v, i) => x(report.frequencies[i]) + "," + y(v)).join(" ");
    inner +=
      '<polyline stroke="black" stroke-width="1.4" fill="none" ' +
      (r === a ? 'stroke-dasharray="4 3"' : "") +
      ' points="' +
      points +
      '"/>';
  }
  svg.innerHTML = inner;
  const out = $("spectrum").querySelector("output");
  out.hidden = true;
  svg.onpointermove = (event) => {
    const p = plotCoords(svg, event);
    const i = Math.max(
      0,
      Math.min(report.frequencies.length - 1, Math.round(((p.x - 30) / 329) * 90) - 1),
    );
    tooltip(
      out,
      report.frequencies[i] +
        " Hz    " +
        b.mean_psd[i].toFixed(2) +
        " / " +
        a.mean_psd[i].toFixed(2) +
        " µV²/Hz",
      p.px,
      p.py,
    );
  };
  svg.onpointerleave = () => {
    out.hidden = true;
  };
}
function results() {
  const filter = $("filter").value,
    order = $("sort").value;
  const cutoff = Number($("cutoff").value) / 100;
  const isOriginal = cutoff === 0.5;
  const counts = [
    [0, 0],
    [0, 0],
  ];
  const subset = [];
  for (const r of rows) {
    const i = labels.indexOf(r.condition),
      j = decision(r);
    counts[i][j]++;
    if (filter === "all" || filter === String(i) + j || (filter === "errors" && i !== j))
      subset.push(r);
  }
  const hits = counts[0][0] + counts[1][1];
  $("threshold").textContent = pct(cutoff, 0);
  $("summary").textContent = hits + " / 72 correct (" + pct(hits / rows.length, 1) + ")";
  $("comparison").textContent =
    "Always predicting baseline gets 36 / 72 (50%). " +
    (isOriginal
      ? "Macro F1 = " +
        report.metrics.macro_f1.toFixed(3) +
        ". Participant bootstrap interval (95%) = " +
        report.accuracy_interval.map((v) => pct(v, 1)).join("–") +
        "."
      : "The published model gets " + count + " / 72 at 50%.");
  $("whatif").textContent =
    (isOriginal ? "Original cutoff. " : "Exploring a new cutoff on the same data. ") +
    "Scores above " +
    pct(cutoff, 0) +
    " predict arithmetic. CSV and JSON always use 50%.";
  $("reset").disabled = isOriginal;
  const matrix = $("matrix").tBodies[0];
  matrix.replaceChildren();
  counts.forEach((line, i) => {
    const buttons = line.map((n, j) => {
      const key = String(i) + j;
      const control = document.createElement("button");
      control.setAttribute("aria-label", n + " actual " + labels[i] + " predicted " + labels[j]);
      control.setAttribute("aria-pressed", String(filter === key));
      control.textContent = n;
      control.onclick = () => {
        $("filter").value = filter === key ? "all" : key;
        results();
        matrix.rows[i].cells[j + 1].querySelector("button").focus({ preventScroll: true });
      };
      return control;
    });
    tableRow(matrix, [title(labels[i]), ...buttons]);
  });
  const outcomes = [0, 0, 0];
  for (const { a, b } of cases) outcomes[decision(a) + 1 - decision(b)]++;
  $("outcomes").textContent =
    "Both correct for " +
    outcomes[2] +
    " people, one correct for " +
    outcomes[1] +
    " and neither correct for " +
    outcomes[0] +
    ".";
  $("ordered").textContent =
    "The arithmetic recording scores higher in " +
    pairs.ordered +
    " of 36 pairs. Moving the cutoff changes the decisions but leaves the ordering alone.";
  $("count").textContent = subset.length + " / 72";
  if (order === "score") subset.sort((a, b) => b.task_score - a.task_score);
  if (order === "close")
    subset.sort((a, b) => Math.abs(a.task_score - cutoff) - Math.abs(b.task_score - cutoff));
  const body = $("records").tBodies[0];
  body.replaceChildren();
  for (const r of subset) {
    const label = labels[decision(r)];
    tableRow(body, [
      r.subject_id,
      openRow(r, title(r.condition)),
      score(r),
      title(label),
      label === r.condition ? "Yes" : "No",
    ]);
  }
  if (!subset.length) tableRow(body, ["No recordings match this filter."]).cells[0].colSpan = 5;
}
function changeCase(id, condition = selected.condition) {
  location.hash = link(cases[Number(id)][condition === "arithmetic" ? "a" : "b"]);
}
function route() {
  const [page, id, condition, requested, row, col] = location.hash.slice(1).split("/");
  const view = ["method", "results", "models", "replication"].includes(page) ? page : "record";
  if (ids.includes(id) && labels.includes(condition))
    selected = cases[Number(id)][condition === "baseline" ? "b" : "a"];
  for (const name of ["method", "results", "models", "replication", "record"])
    $(name + "-view").hidden = name !== view;
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash.split("/")[0] === "#" + view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (Object.hasOwn(models, requested)) method = requested;
  $("record-link").href = link(selected);
  $("compare-record").href = $("models-link").href = methodLink(method, rows.indexOf(selected));
  const map = view === "models" && method === "mdm" && channels.includes(row) && channels.includes(col);
  if (map) {
    $("map-row").value = String(channels.indexOf(row));
    $("map-col").value = String(channels.indexOf(col));
  }
  if (view === "models") showModels();
  if (view === "record") renderCase();
  if (view === "results") results();
  if (view === "replication") replication();
  document.title =
    "EEGazeML — " +
    (view === "record"
      ? "Subject " + selected.subject_id + " / " + title(selected.condition)
      : title(view));
  if (view !== "models" || document.body.dataset.view !== "models") window.scrollTo(0, 0);
  if (map) {
    $("map-title").focus({ preventScroll: true });
    $("spatial").scrollIntoView();
  }
  document.body.dataset.view = view;
}
function step(delta) {
  changeCase(ids[(Number(selected.subject_id) + delta + ids.length) % ids.length]);
}
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("subject").onchange = (event) => changeCase(event.target.value);
$("error").onclick = () => {
  const index = rows.indexOf(selected);
  const nextError = rows
    .slice(index + 1)
    .concat(rows.slice(0, index + 1))
    .find((row) => !correct(row));
  if (nextError) location.hash = link(nextError);
};
$("share").onclick = () => copyLink("share", link(selected));
async function copyLink(button, path) {
  const canonical = new URL(
    path,
    location.protocol === "file:" ? "https://taz33m.github.io/EEGazeML/" : location.href,
  );
  try {
    await navigator.clipboard.writeText(canonical.href);
    $(button).textContent = "Copied";
    setTimeout(() => {
      $(button).textContent = "Copy link";
    }, 1500);
  } catch {
    window.prompt("Copy this recording link", canonical.href);
  }
}
document.querySelectorAll('[name="condition"]').forEach((el) => {
  el.onchange = () => changeCase(selected.subject_id, el.value);
});
$("filter").onchange = $("sort").onchange = $("cutoff").oninput = results;
$("reset").onclick = () => {
  $("cutoff").value = 50;
  results();
};
for (const id of ids) $("subject").add(new Option("Subject " + id, id));
channels.forEach((name, i) => $("channel").add(new Option(name, String(i))));
$("headline").textContent =
  "Five bands · " + count + " / 72 correct (" + pct(report.metrics.accuracy, 1) + ")";
$("pair-note").textContent = defaultCaption;
$("story").textContent =
  defaultCaption +
  " For subject 00 the score rose from " +
  score(rows[0]) +
  " to " +
  score(rows[1]) +
  ". Both scores fell below the cutoff, so the model predicted baseline twice.";
if (location.protocol === "file:") {
  $("offline").hidden = true;
  $("film").href = "https://taz33m.github.io/EEGazeML/film/";
  $("simulator").href = "https://taz33m.github.io/EEGazeML/simulator/";
}
exportTable();
initCompare();
window.addEventListener("hashchange", route);
route();
