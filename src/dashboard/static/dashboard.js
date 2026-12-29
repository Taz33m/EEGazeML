import { drawMap, drawSpectrum, drawTraces } from "./plots.js";

const $ = selector => document.querySelector(selector);
const all = selector => document.querySelectorAll(selector);
const title = name => name[0].toUpperCase() + name.slice(1);
const percent = value => (100 * value).toFixed(1) + "%";
const signed = value => (value > 0 ? "+" : "") + value.toFixed(2);
const element = (tag, text = "") => {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
};
const pressed = (button, active) => button.setAttribute("aria-pressed", String(active));

let report, data, subject, pending;
let condition = "baseline";
let seconds = 4;

async function fetchJSON(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

// Commit the report and signal pair together so a slower request can never
// overwrite a newly selected effect or subject.
async function load() {
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const effect = $("#effect").value;
  const frozen = document.body.dataset.static === "true";
  const path = (file, endpoint) => frozen ?
    "./" + effect + "/" + file : "/" + endpoint + "?effect=" + effect;
  $("#error").hidden = true;
  if (!report) $("#status").textContent = "Loading simulated recordings…";
  $("main").setAttribute("aria-busy", "true");
  $("#csv").hidden = true;
  try {
    const result = report?.effect === effect ? report :
      await fetchJSON(path("report.json", "model-info"), controller.signal);
    const id = subject ?? result.test_subjects[0];
    const recording = await fetchJSON(path(id + ".json", "signals/" + id), controller.signal);
    if (controller.signal.aborted) return;
    report = result;
    data = recording;
    subject = id;
    $("#subject").replaceChildren(...report.test_subjects.map(key => new Option("Subject " + key, key)));
    $("#subject").value = subject;
    $("#csv").href = path("predictions.csv", "predictions.csv");
    $("#csv").hidden = false;
    $("#json").href = path("report.json", "report.json");
    $("#intercept").textContent = signed(report.logistic.intercept);
    $("#status").textContent = "";
    $("main").setAttribute("aria-busy", "false");
    pending = null;
    showView();
  } catch (error) {
    if (controller.signal.aborted) return;
    $("#status").textContent = "";
    $("main").setAttribute("aria-busy", "false");
    $("#explore-view").hidden = $("#evaluation-view").hidden = true;
    $("#error").hidden = false;
    $("#summary").textContent = "Check the connection and retry.";
  }
}

function showView() {
  if (!report || pending) return;
  const evaluate = location.hash === "#evaluation";
  const name = evaluate ? "Model evaluation" : "Signal explorer";
  document.title = "EEGazeML · " + name;
  $("#heading").textContent = name;
  for (const link of all("nav a")) {
    if (link.hash === (evaluate ? "#evaluation" : "#explore")) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("#explore-view").hidden = evaluate;
  $("#evaluation-view").hidden = !evaluate;
  $("#summary").textContent = evaluate ?
    report.train_subjects.length + " training subjects · " + report.test_subjects.length +
      " test subjects · " + report.predictions.length + " test recordings" :
    report.test_subjects.length + " held-out subjects · " + report.channels.length +
      " channels · " + report.sample_rate_hz + " Hz · " + report.duration_seconds + " s";
  if (evaluate) showEvaluation();
  else showRecording();
}

function showRecording() {
  const pair = report.predictions.filter(row => row.subject_id === subject);
  const current = pair.find(row => row.condition === condition);
  const match = current.prediction === condition;
  for (const button of all("[data-condition]")) pressed(button, button.dataset.condition === condition);
  $("#match").textContent = match ? "Correct" : "Misclassified";
  $("#match").classList.toggle("error", !match);
  $("#prediction").textContent = title(current.prediction);
  $("#baseline-score").textContent = "Baseline " + percent(1 - current.task_score);
  $("#task-score").textContent = "Arithmetic " + percent(current.task_score);
  $("#baseline-bar").style.width = percent(1 - current.task_score);
  const limit = Math.max(...Object.values(current.contributions).map(Math.abs), 0.01);
  $("#contributions").replaceChildren();
  $("#power tbody").replaceChildren();
  for (const band of report.feature_names) {
    const value = current.contributions[band];
    const item = element("div");
    item.className = "contribution";
    const track = element("div"), bar = element("div");
    track.className = "track";
    bar.className = value < 0 ? "negative" : "positive";
    bar.style.width = percent(Math.abs(value) / (2 * limit));
    track.append(bar);
    item.append(element("span", title(band)), track, element("span", signed(value)));
    $("#contributions").append(item);
    const row = $("#power tbody").insertRow();
    row.insertCell().append(title(band), element("small", report.bands_hz[band].join("–") + " Hz"));
    for (const item of pair) {
      const cell = row.insertCell();
      cell.textContent = item.power[band].toFixed(2);
      cell.classList.toggle("active", item.condition === condition);
    }
  }
  draw();
}

function draw(plot, pointer) {
  if (!data || $("#explore-view").hidden) return;
  $("#start").setAttribute("aria-valuetext", $("#start").value + " seconds");
  if (plot !== "spectrum") {
    drawTraces($("#trace"), report, data.recordings[condition], $("#channels").value,
      Number($("#start").value), seconds, pointer);
  }
  if (plot !== "trace") drawSpectrum($("#spectrum"), report, data, pointer);
}

function showEvaluation() {
  const { metrics, predictions, baseline_metrics, labels } = report;
  $("#accuracy").textContent = percent(metrics.accuracy);
  $("#majority").textContent = percent(baseline_metrics.accuracy);
  $("#f1").textContent = metrics.macro_f1.toFixed(3);
  const correct = predictions.filter(r => r.prediction === r.condition).length;
  $("#evaluation-note").textContent = correct + " of " + predictions.length +
    " simulated recordings classified correctly. The majority rule always selects baseline on this balanced split.";
  $("#matrix tbody").replaceChildren();
  metrics.confusion_matrix.forEach((counts, i) => {
    const row = $("#matrix tbody").insertRow();
    row.append(element("th", title(labels[i])));
    counts.forEach((count, j) => {
      const button = element("button", count);
      button.classList.toggle("correct", i === j);
      button.dataset.cell = String(i) + j;
      button.setAttribute("aria-label", count + " actual " + labels[i] + " predicted " + labels[j]);
      button.onclick = () => {
        $("#filter").value = $("#filter").value === button.dataset.cell ? "all" : button.dataset.cell;
        filterRows();
      };
      row.insertCell().append(button);
    });
  });
  filterRows();
}

function filterRows() {
  const filter = $("#filter").value;
  for (const button of all("[data-cell]")) pressed(button, button.dataset.cell === filter);
  const rows = $("#rows");
  rows.replaceChildren();
  for (const item of report.predictions) {
    const key = String(report.labels.indexOf(item.condition)) + report.labels.indexOf(item.prediction);
    if (filter === "wrong" ? item.condition === item.prediction : filter !== "all" && key !== filter) continue;
    const row = rows.insertRow();
    row.insertCell().textContent = item.subject_id;
    row.insertCell().textContent = title(item.condition);
    row.insertCell().textContent = title(item.prediction);
    row.insertCell().textContent = percent(item.task_score);
    const view = element("button", "Inspect");
    view.setAttribute("aria-label", "Inspect subject " + item.subject_id + " " + item.condition);
    view.onclick = () => {
      condition = item.condition;
      subject = item.subject_id;
      load();
      location.hash = "explore";
      window.scrollTo(0, 0);
    };
    row.insertCell().append(view);
  }
  $("#count").textContent = rows.childElementCount;
  if (!rows.childElementCount) {
    const empty = rows.insertRow().insertCell();
    empty.colSpan = 5;
    empty.textContent = "No test recordings match this filter.";
  }
}

function showMap() {
  const band = $("#map-band").value;
  const name = $("#map-channel").value;
  const index = report.channels.indexOf(name);
  const powers = report.labels.map(label => data.recordings[label].band_power[band]);
  const max = Math.max(...powers.flat());
  $("#map-info").textContent = "Subject " + subject +
    " · Schematic positions. Darker electrodes show greater power on the same scale across both recordings.";
  $("#map-max").textContent = max.toFixed(2) + " µV²";
  report.labels.forEach((label, i) => {
    $("#map-" + label + "-value").textContent = name + "  ·  " + powers[i][index].toFixed(2) + " µV²";
    drawMap($("#map-" + label), report.channels, powers[i], max, name, selected => {
      $("#map-channel").value = selected;
      showMap();
    });
  });
}
$("#open-map").onclick = () => {
  if (!$("#map-band").options.length) {
    for (const band of report.feature_names) {
      $("#map-band").add(new Option(title(band) + " · " + report.bands_hz[band].join("–") + " Hz", band));
    }
    for (const name of report.channels) $("#map-channel").add(new Option(name, name));
    $("#map-band").value = "alpha";
    $("#map-channel").value = "O1";
  }
  showMap();
  $("#map").showModal();
};
$("#map-band").onchange = $("#map-channel").onchange = showMap;

function stepSubject(step) {
  const ids = report.test_subjects;
  subject = ids[(ids.indexOf(subject) + step + ids.length) % ids.length];
  load();
}
$("#effect").onchange = load;
$("#subject").onchange = event => { subject = event.target.value; load(); };
$("#previous").onclick = () => stepSubject(-1);
$("#next").onclick = () => stepSubject(1);
$("#channels").onchange = () => draw("trace");
$("#start").oninput = () => draw("trace");
$("#filter").onchange = filterRows;
$("#retry").onclick = load;
$("#methods").onclick = () => $("#guide").showModal();
$("#go-evaluation").onclick = () => $("#guide").close();
for (const button of all("[data-condition]")) {
  button.onclick = () => { condition = button.dataset.condition; showRecording(); };
}
for (const button of all("[data-seconds]")) {
  button.onclick = () => {
    seconds = Number(button.dataset.seconds);
    $("#start").max = report.duration_seconds - seconds;
    $("#start").disabled = seconds === report.duration_seconds;
    for (const item of all("[data-seconds]")) pressed(item, item === button);
    draw("trace");
  };
}
for (const plot of all(".plot")) {
  new ResizeObserver(() => draw(plot.id)).observe(plot);
  plot.onpointermove = event => draw(plot.id, event.clientX - plot.getBoundingClientRect().left);
  plot.onpointerleave = () => draw(plot.id);
}
window.addEventListener("hashchange", () => { showView(); window.scrollTo(0, 0); });
load();
