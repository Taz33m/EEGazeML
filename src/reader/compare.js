// Compare the same independently held-out decisions. No model is fitted in the browser.
"use strict";
const $ = (id) => document.getElementById(id);
const comparison = JSON.parse($("model-data").textContent);
const { models } = comparison;
let method = "mdm";
const marginAt = (key, i) => models[key].margins[i];
const prediction = (key, i) => labels[Number(marginAt(key, i) > 0)];
const isHit = (key, i) => prediction(key, i) === rows[i].condition;
const methodLink = (key, i) => "#models/" + rows[i].subject_id + "/" + rows[i].condition + "/" + key;
const outcome = (key, i) =>
  isHit("original", i) ? (isHit(key, i) ? "right" : "lost") : isHit(key, i) ? "fixed" : "wrong";
const recipes = {
  original:
    "Five scalp averages and logistic regression. This is the reference used on the Recordings and Results pages.",
  electrode:
    "Keep all 19 electrodes separate in each of the five frequency bands, then fit the same logistic regression.",
  shape:
    "At each electrode, remove its average log power across bands. This preserves the spectral shape while removing a common gain.",
  mdm: "Compare the spatial covariance of the recording with the two class means. The closer class wins.",
  cbramod:
    "A frozen EEG transformer encodes twelve 5-second windows. A ridge classifier fits the pooled features from the other 35 people.",
  vote: "Electrode power, covariance and CBraMod each get one vote per recording. Two matching votes decide the label.",
  diagonal:
    "Discard the off-diagonal entries of each covariance matrix. Keep one variance per electrode.",
  spectrum:
    "Keep only the sorted eigenvalues. This discards the spatial orientation of the covariance matrix.",
  scale:
    "Keep only the sum of the diagonal entries. This reduces the recording to one scale measurement.",
  normalized:
    "Divide each matrix by the sum of its diagonal entries before finding the class means. This removes overall scale.",
};
const signedPoints = (n) => (n > 0 ? "+" : "") + (100 * n).toFixed(1);
const contrastAt = (key, i, label) => {
  const a = document.createElement("a");
  a.href = methodLink(key, i);
  a.textContent = label;
  return a;
};

function compareExport() {
  const header = [
    "subject",
    "recording",
    "method",
    "exploratory",
    "prediction",
    "margin",
    "correct",
    "versus_five_bands",
    "source",
    "license",
  ];
  const table = [header];
  for (const [key, model] of Object.entries(models)) {
    rows.forEach((r, i) => {
      table.push([
        r.subject_id,
        r.condition,
        model.name,
        model.exploratory,
        prediction(key, i),
        marginAt(key, i),
        isHit(key, i),
        outcome(key, i),
        "Zyma et al. EEGMat 1.0.0 https://physionet.org/content/eegmat/1.0.0/",
        "https://opendatacommons.org/licenses/by/1-0/",
      ]);
    });
  }
  download("download-methods", table.map((row) => row.join(",")).join("\r\n") + "\r\n", "text/csv");
}

function standings(index) {
  $("models-table").replaceChildren();
  $("variants-table").replaceChildren();
  $("case-models").replaceChildren();
  for (const [key, m] of Object.entries(models)) {
    const table = $(m.exploratory ? "variants-table" : "models-table");
    const tr = tableRow(table, [
      contrastAt(key, index, m.name),
      m.correct + "/72",
      pct(m.accuracy, 1),
      m.macro_f1.toFixed(3),
      m.both + "/36",
      m.fixed,
      m.lost,
      key === "original" ? "—" : signedPoints(m.delta),
      key === "original" ? "—" : m.interval.map(signedPoints).join(" to "),
    ]);
    if (key === method) tr.dataset.current = "true";
    if (m.exploratory && key !== method) continue;
    const caseRow = tableRow($("case-models"), [
      contrastAt(key, index, m.name),
      title(prediction(key, index)),
      isHit(key, index) ? "Yes" : "No",
      signed(marginAt(key, index)),
    ]);
    if (key === method) caseRow.dataset.current = "true";
  }
}
function changes(index) {
  const container = $("changes");
  const titles = { fixed: "corrected", lost: "lost", right: "both correct", wrong: "both wrong" };
  const symbols = { fixed: "+", lost: "−", right: "·", wrong: "×" };
  const n = window.innerWidth < 500 ? 9 : window.innerWidth < 900 ? 18 : 36;
  container.replaceChildren();
  for (let start = 0; start < ids.length; start += n) {
    const table = document.createElement("table");
    tableRow(table.createTHead(), ["ID", ...ids.slice(start, start + n)], true);
    const body = table.createTBody();
    for (let j = 0; j < 2; j++) {
      const tr = body.insertRow();
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = title(labels[j]);
      tr.append(th);
      for (let k = start; k < start + n; k++) {
        const i = k * 2 + j;
        const state = outcome(method, i);
        const a = contrastAt(method, i, symbols[state]);
        a.title = "Subject " + ids[k] + ", " + labels[j] + ", " + titles[state];
        a.setAttribute("aria-label", a.title);
        a.dataset.outcome = state;
        if (i === index) a.setAttribute("aria-current", "true");
        tr.insertCell().append(a);
      }
    }
    container.append(table);
  }
}
function paragraph(text, css = "") {
  const p = document.createElement("p");
  p.textContent = text;
  p.className = css;
  $("why-case").append(p);
}
function explanation(index) {
  const m = models[method],
    container = $("why-case");
  container.replaceChildren();
  $("why-heading").textContent = m.name;
  if (m.terms) {
    paragraph(
      "Log-odds contributions by electrode and band. Darker cells have a larger absolute effect. Choose a cell to inspect it.",
    );
    const values = m.terms[index];
    const max = Math.max(...values.flat().map(Math.abs));
    const info = document.createElement("p");
    info.id = "term-detail";
    const table = document.createElement("table");
    table.className = "heat";
    const describe = (i, j) => {
      const term = values[i][j],
        channel = channels[j],
        band = bands[i];
      return (
        channel +
        " · " +
        title(band) +
        " · " +
        rows[index].band_power[band][j].toFixed(2) +
        " µV² · " +
        signed(term) +
        " log odds toward " +
        (term > 0 ? "arithmetic" : "baseline")
      );
    };
    for (let offset = 0; offset < 19; offset += 10) {
      tableRow(table, ["Band", ...channels.slice(offset, offset + 10)], true);
      bands.forEach((band, i) => {
        const buttons = values[i].slice(offset, offset + 10).map((v, k) => {
          const j = offset + k;
          const cell = document.createElement("button");
          cell.type = "button";
          const light = Math.round(250 * (1 - Math.sqrt(Math.abs(v) / max)));
          cell.style.backgroundColor = "rgb(" + [light, light, light].join(",") + ")";
          cell.style.color = light < 118 ? "white" : "black";
          cell.textContent = v > 0 ? "+" : "−";
          cell.setAttribute("aria-label", describe(i, j));
          cell.onclick =
            cell.onpointerenter =
            cell.onfocus =
              () => {
                info.textContent = describe(i, j);
              };
          if (Math.abs(v) === max) info.textContent = describe(i, j);
          return cell;
        });
        tableRow(table, [title(band), ...buttons]);
      });
    }
    container.append(table, info);
    paragraph(
      "Intercept " +
        signed(m.intercepts[index]) +
        " plus all 95 contributions = " +
        signed(m.margins[index]) +
        " log odds.",
      "equation",
    );
  } else if (method === "mdm") {
    const [d0, d1] = m.distances[index];
    paragraph("Distance from this recording to each class mean. A shorter bar means a closer match.");
    const table = document.createElement("table");
    const max = Math.max(d0, d1);
    [d0, d1].forEach((v, k) => {
      const scale = document.createElement("span");
      scale.className = "bar";
      const fill = document.createElement("i");
      fill.style.width = (100 * v) / max + "%";
      scale.append(fill);
      const tr = tableRow(table, [title(labels[k]), scale, v.toFixed(4)]);
      tr.cells[1].className = "distance-scale";
    });
    container.append(table);
    paragraph(
      d0.toFixed(4) +
        " − " +
        d1.toFixed(4) +
        " ≈ " +
        signed(d0 - d1) +
        ". The closer match is " +
        prediction(method, index) +
        ".",
      "equation",
    );
    paragraph(
      "Each minute combines 30 two-second windows. The model compares the way 19 electrodes vary together. Distance is measured on the space of positive-definite matrices.",
    );
    const pair = document.createElement("a");
    pair.id = "inspect-pair";
    pair.href = pairLink();
    pair.textContent = "Compare electrode pairs ↓";
    pair.onclick = () => {
      if (location.hash === pair.hash) $("map-title").focus();
    };
    container.append(pair);
  } else if (method === "vote") {
    const list = document.createElement("ul");
    for (const key of ["electrode", "mdm", "cbramod"]) {
      const item = document.createElement("li");
      item.append(contrastAt(key, index, models[key].name), " → " + prediction(key, index));
      list.append(item);
    }
    container.append(list);
    const n = (m.margins[index] + 3) / 2;
    paragraph(
      n +
        " arithmetic, " +
        (3 - n) +
        " baseline. The majority predicts " +
        prediction(method, index) +
        ".",
      "equation",
    );
  } else if (method === "cbramod") {
    paragraph(
      "The encoder produces 200 features per electrode. We average over time, keep the 19 electrodes separate and fit a ridge classifier to the 3,800 features per recording.",
    );
    paragraph(
      "Ridge score " + signed(m.margins[index]) + " → " + prediction(method, index) + ".",
      "equation",
    );
    paragraph(
      "Only the linear head is trained on the 70 other recordings. CBraMod reports pretraining on TUEG and separate evaluation on EEGMat. A recording-level pretraining manifest was unavailable.",
    );
  } else if (method === "original") {
    paragraph(
      "Model score " +
        score(rows[index]) +
        ". Open the traces to see all five log-odds contributions, the intercept and the training statistics.",
    );
  } else {
    paragraph(recipes[method]);
    paragraph(
      "Exploratory margin " + signed(m.margins[index]) + " → " + prediction(method, index) + ".",
      "equation",
    );
    paragraph(
      "We chose this check after seeing the first six methods. Its performance on new data is unknown.",
    );
  }
}
function showModels() {
  const index = rows.indexOf(selected),
    m = models[method];
  const previous = document.activeElement.closest(
    "#models-table, #variants-table, #changes, #case-models",
  );
  if (m.exploratory) $("follow-up").open = true;
  standings(index);
  changes(index);
  explanation(index);
  showSpatial();
  if (previous) {
    const target = previous.querySelector("a[aria-current], tr[data-current] a");
    target?.focus({ preventScroll: true });
    if (previous.id === "changes" && window.innerWidth < 930) $("case-name").focus();
  }
  $("contrast").textContent = method === "original" ? "Original decisions" : m.name + " vs five bands";
  $("recipe").textContent = recipes[method];
  $("uncertainty").textContent =
    method === "original"
      ? ""
      : "Change " +
        signedPoints(m.delta) +
        " percentage points. Participant bootstrap interval " +
        m.interval.map(signedPoints).join(" to ") +
        " points. Both recordings correct for " +
        m.both +
        " of 36 people.";
  $("see-record").href = link(selected);
  $("case-name").textContent = "Subject " + selected.subject_id + " / " + title(selected.condition);
  const text = {
    right: "Both models are correct.",
    wrong: "Both models miss this recording.",
    fixed: "This corrects a five-band error.",
    lost: "The original prediction was correct.",
  };
  $("case-diff").textContent =
    m.name +
    " predicts " +
    prediction(method, index) +
    ". " +
    (method === "original" ? "" : text[outcome(method, index)]);
  $("jump-fix").disabled = m.fixed === 0;
  $("jump-loss").disabled = m.lost === 0;
  $("jump-fix").textContent = "Next correction (" + m.fixed + ")";
  $("jump-loss").textContent = "Next loss (" + m.lost + ")";
  const c = comparison.control;
  $("randomization").textContent =
    "We randomly swapped conditions within people and refit electrode power in all 36 folds, " +
    c.runs +
    " times. Mean accuracy was " +
    pct(c.mean, 1) +
    ". Only " +
    c.at_least_observed +
    " runs reached " +
    models.electrode.correct +
    " correct decisions.";
}
function jumpTo(wanted) {
  const index = rows.indexOf(selected);
  for (let offset = 1; offset <= rows.length; offset++) {
    const i = (index + offset) % rows.length;
    if (outcome(method, i) === wanted) {
      location.hash = methodLink(method, i);
      break;
    }
  }
}
function showTiming() {
  const tasks = {
    condition_first: "Task, first 30 s",
    condition_second: "Task, last 30 s",
    timing_baseline: "Time, baseline",
    timing_arithmetic: "Time, arithmetic",
  };
  for (const [key, name] of Object.entries(tasks)) {
    const values = comparison.timing[key];
    const correct = values.filter((m, i) => Number(m > 0) === i % 2).length;
    const ranked = values.filter((m, i) => i % 2 === 1 && m > values[i - 1]).length;
    tableRow($("timing"), [name, correct + "/72", pct(correct / 72, 1), ranked + "/36"]);
  }
}
function initCompare() {
  initSpatial();
  initReplication();
  showTiming();
  compareExport();
  $("jump-fix").onclick = () => jumpTo("fixed");
  $("jump-loss").onclick = () => jumpTo("lost");
  $("share-compare").onclick = () =>
    copyLink("share-compare", methodLink(method, rows.indexOf(selected)));
  window.addEventListener("resize", () => {
    if (!$("models-view").hidden) changes(rows.indexOf(selected));
  });
}

// Both maps share the same channel order, scale and selection. Pixel positions
// use a 21 × 21 coordinate system, leaving two cells for each axis.
function initSpatial() {
  $("share-pair").onclick = () => copyLink("share-pair", pairLink());

  for (const menu of [$("map-row"), $("map-col")]) {
    channels.forEach((name, i) => menu.add(new Option(name, String(i))));
    menu.onchange = updatePair;
  }
  $("map-col").value = "1";
  for (const label of labels) {
    const canvas = $("map-" + label);
    canvas.onclick = (event) => {
      const box = canvas.getBoundingClientRect();
      const row = Math.floor(((event.clientY - box.top) / box.height) * 21) - 2;
      const col = Math.floor(((event.clientX - box.left) / box.width) * 21) - 2;
      if (!channels[row] || !channels[col]) return;
      $("map-row").value = String(row);
      $("map-col").value = String(col);
      updatePair();
    };
  }
}
function updatePair() {
  showSpatial();
  if (location.hash.split("/").length === 6) history.replaceState(null, "", pairLink());
}
function pairLink() {
  return (
    methodLink("mdm", rows.indexOf(selected)) +
    "/" +
    channels[$("map-row").value] +
    "/" +
    channels[$("map-col").value]
  );
}
function drawMap(canvas, packed, row, col) {
  const n = channels.length;
  const at = (a, b) => {
    const i = Math.min(a, b),
      j = Math.max(a, b);
    return packed[i * n - (i * (i + 1)) / 2 + j];
  };
  const correlation = (i, j) => at(i, j) / Math.sqrt(at(i, i) * at(j, j));
  const ctx = canvas.getContext("2d");
  const unit = canvas.width / (n + 2);
  ctx.setTransform(unit, 0, 0, unit, 0, 0);
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, n + 2, n + 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (let i = 0; i < n; i++) {
    ctx.fillStyle = "black";
    ctx.font = (i === row ? "bold " : "") + "0.66px Arial";
    ctx.fillText(channels[i], 0.9, i + 2.5);
    ctx.save();
    ctx.translate(i + 2.5, 0.9);
    ctx.rotate(-Math.PI / 2);
    ctx.font = (i === col ? "bold " : "") + "0.66px Arial";
    ctx.fillText(channels[i], 0, 0);
    ctx.restore();
    for (let j = 0; j < n; j++) {
      const light = Math.round(127.5 * (1 - correlation(i, j)));
      ctx.fillStyle = "rgb(" + [light, light, light].join(",") + ")";
      ctx.fillRect(j + 2, i + 2, 0.98, 0.98);
    }
  }
  ctx.lineWidth = 0.1;
  for (const [offset, color] of [
    [0, "black"],
    [0.1, "white"],
    [0.2, "black"],
  ]) {
    ctx.strokeStyle = color;
    ctx.strokeRect(col + 2 + offset, row + 2 + offset, 1 - 2 * offset, 1 - 2 * offset);
  }
  return [at(row, col), correlation(row, col)];
}
function showSpatial() {
  $("spatial").hidden = method !== "mdm";
  if ($("spatial").hidden) return;
  $("inspect-pair").href = pairLink();
  const id = selected.subject_id;
  const row = Number($("map-row").value),
    col = Number($("map-col").value);
  $("map-title").textContent = "Subject " + id + " / Electrode pairs";
  $("pair-label").textContent = channels[row] + " × " + channels[col];
  const stats = $("pair-stats");
  stats.replaceChildren();
  const values = labels.map((label) => {
    const data = comparison.triangles[id][label];
    const pair = drawMap($("map-" + label), data, row, col);
    $("value-" + label).textContent = $("pair-label").textContent + " · " + signed(pair[1]);
    tableRow(stats, [title(label), ...pair.map((x) => x.toFixed(3))]);
    return pair;
  });
  tableRow(stats, ["Change", ...values[1].map((x, i) => signed(x - values[0][i]))]);
}

function replication() {
  const { counts, summary } = comparison.replication;
  const table = $("cohorts");
  table.replaceChildren();
  for (const [key, reference] of [
    ["bands", "original"],
    ["full", "mdm"],
    ["normalized", "normalized"],
  ]) {
    const a = models[reference],
      b = summary.models[key];
    tableRow(table, [
      a.name,
      a.correct + "/72 · " + pct(a.accuracy, 1),
      b.correct + "/1740 · " + pct(b.accuracy, 1),
    ]);
  }
  $("repeat-interval").textContent =
    "In Shin B, the change was " +
    signedPoints(summary.normalized_minus_full) +
    " percentage points. The 95% interval from resampling people was " +
    summary.interval.map(signedPoints).join(" to ") +
    " points. The data are consistent with a loss or a small gain.";
  const results = document.querySelector("#repeat-table tbody");
  results.replaceChildren();
  const filter = $("repeat-class").value;
  const hits = (pair) => (filter === "both" ? pair[0] + pair[1] : pair[Number(filter)]);
  const people = counts.bands.map((pair, i) => {
    const full = hits(counts.full[i]),
      unit = hits(counts.normalized[i]);
    return { id: i + 1, bands: hits(pair), full, unit, change: unit - full };
  });
  if ($("repeat-sort").value === "change") people.sort((a, b) => b.change - a.change);
  const better = people.filter((p) => p.change > 0).length,
    worse = people.filter((p) => p.change < 0).length;
  $("repeat-diff").textContent =
    (filter === "both" ? 60 : 30) +
    " trials each. Unit trace improved " +
    better +
    " scores, tied " +
    (people.length - better - worse) +
    " and lowered " +
    worse +
    ".";
  for (const p of people) {
    const bar = document.createElement("span"),
      fill = document.createElement("i");
    bar.className = "bar";
    bar.setAttribute("aria-hidden", "true");
    fill.style.width = (100 * Math.abs(p.change)) / 60 + "%";
    fill.style.left = 50 + (100 * Math.min(p.change, 0)) / 60 + "%";
    bar.append(fill);
    tableRow(results, [p.id, p.bands, p.full, p.unit, (p.change > 0 ? "+" : "") + p.change, bar]);
  }
}
function initReplication() {
  $("repeat-sort").onchange = $("repeat-class").onchange = replication;
  const { counts, calibration, source, labels: conditions } = comparison.replication;
  for (const [key, name] of [
    ["unmodified", "Without calibration"],
    ["aligned", "With calibration"],
  ]) {
    const rows = calibration[key];
    const hits = rows.reduce((total, [a, b]) => total + a + b, 0);
    const oneLabel = rows.filter(([a, b]) => Math.abs(a - b) === 20).length;
    tableRow($("calibration"), [name, hits + "/1160", pct(hits / 1160, 1), oneLabel + "/29"]);
  }
  const table = [
    "participant,condition,trials,bands_correct,full_correct,unit_trace_correct,later_trials,later_full_correct,later_aligned_correct,source",
  ];
  counts.bands.forEach((pair, i) =>
    conditions.forEach((condition, j) => {
      table.push(
        [
          i + 1,
          condition,
          30,
          pair[j],
          counts.full[i][j],
          counts.normalized[i][j],
          20,
          calibration.unmodified[i][j],
          calibration.aligned[i][j],
          '"' + source + '"',
        ].join(","),
      );
    }),
  );
  download("download-counts", table.join("\r\n") + "\r\n", "text/csv");
}
