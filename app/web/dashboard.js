const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat();
const percent = (value, digits = 1) => value == null ? "—" : `${(100 * value).toFixed(digits)}%`;
const count = (value) => value == null ? "—" : number.format(value);
const pages = { overview: "Overview", hardware: "Hardware", performance: "Performance", history: "Event log" };

let state;
let metadata;
let reports;
let page = "overview";
let jobs = Promise.resolve();
let tickTimer;
let snapshotAt = 0;
let activeTile = -1;
let pendingVerification = false;
let verifiedTiles = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function text(id, value) {
  $(id).textContent = value;
}

function showNotice(message = "") {
  text("notice", message);
  $("notice").hidden = !message;
}

async function api(path, body) {
  const options = {};
  if (body !== undefined) {
    options.method = "POST";
    options.headers = { "X-SteelVision": "dashboard" };
    if (body instanceof FormData) {
      options.body = body;
    } else {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
  }
  const response = await fetch("/api/" + path, options);
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The simulator did not respond.");
  return data;
}

function enqueue(job, onError = showNotice) {
  const result = jobs.then(job);
  jobs = result.catch((error) => onError(error.message));
  return jobs;
}

function setOptions(select, options) {
  select.replaceChildren(...Object.entries(options).map(([key, label]) => new Option(label, key)));
}

function scheduleTick() {
  clearTimeout(tickTimer);
  if (!state?.running) return;
  const remaining = state.next_ms - (performance.now() - snapshotAt);
  tickTimer = setTimeout(() => {
    enqueue(async () => {
      if (!state.running) return;
      const next = await api("tick", {});
      if (next) update(next);
      else scheduleTick();
    }, (message) => {
      showNotice(message);
      // An API failure is surfaced to the operator. Pause the run before retrying.
      $("pause").disabled = false;
      $("mobile-pause").disabled = false;
    });
  }, Math.max(160, remaining));
}

function syncOutputs() {
  text("speed-out", Number($("speed").value).toFixed(1) + " s");
  text("accept-out", $("accept").value + "%");
  text("reject-out", $("reject").value + "%");
  for (const id of ["speed", "accept", "reject"]) {
    $(id).setAttribute("aria-valuetext", $(id + "-out").textContent);
  }
}

function syncControls() {
  const { model, mode, speed, accept, reject } = state.settings;
  $("model").value = model;
  document.querySelectorAll("input[name=mode]").forEach((radio) => {
    radio.disabled = !metadata.modes.includes(radio.value);
    radio.checked = radio.value === mode;
  });
  $("speed").value = speed;
  $("accept").value = accept;
  $("reject").value = reject;
  syncOutputs();
}

function update(next, controls = false) {
  if (!next) return;
  if (state?.latest?.sheet_id !== next.latest?.sheet_id) activeTile = -1;
  state = next;
  snapshotAt = performance.now();
  if (controls) syncControls();
  renderOverview();
  if (page === "hardware") renderHardware();
  if (page === "history") renderHistory();
  scheduleTick();
}

const tileButtons = Array.from({ length: 8 }, (_, index) => {
  const button = element("button", null, "tile");
  button.type = "button";
  button.append(element("span", `T${String(index + 1).padStart(2, "0")}`));
  button.addEventListener("click", () => {
    activeTile = activeTile === index ? -1 : index;
    renderTileState();
  });
  return button;
});
$("tiles").replaceChildren(...tileButtons);

function renderTileState() {
  const tiles = state.latest?.tiles || [];
  for (const [index, button] of tileButtons.entries()) {
    const tile = tiles[index];
    const name = `Tile ${index + 1}`;
    button.disabled = !tile;
    button.classList.toggle("has-result", Boolean(tile));
    button.dataset.tone = tile?.decision.toLowerCase() || "";
    button.setAttribute("aria-pressed", String(activeTile === index));
    button.setAttribute("aria-label", tile ? `${name}, ${tile.decision}, score ${percent(tile.defect_score)}` : name);
  }
  const selected = tiles[activeTile];
  $("tile-detail").hidden = !selected || $("tiles").hidden;
  if (selected) text("tile-detail", `${selected.tile_id.split("/").at(-1)} · x ${selected.x}, y ${selected.y} · ${selected.decision} · score ${percent(selected.defect_score)} · ${count(selected.cycles)} cycles`);
}

function renderFlow() {
  if (!state) return;
  const remaining = Math.max(0, state.next_ms - (performance.now() - snapshotAt));
  const fraction = 1 - remaining / (state.settings.speed * 1000);
  const stage = !state.running ? (state.latest ? 3 : -1)
    : state.latest ? Math.min(3, Math.max(0, Math.floor(fraction * 4))) : 0;
  [...$("process").children].forEach((step, index) => {
    step.classList.toggle("active", index === stage);
    if (index === stage) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
}

function renderOverview() {
  const { latest, counts, running } = state;
  const sourceList = state.sources.filter((source) => state.settings.selected.includes(source.id));
  text("total", count(state.total));
  text("accepted", count(counts.ACCEPT ?? 0));
  text("reviewed", count(counts.REVIEW ?? 0));
  text("rejected", count(counts.REJECT ?? 0));
  text("flag-rate", `Defect flag rate ${percent(state.flag_rate)}`);
  text("capacity", state.host_capacity == null ? "Host capacity —" : `${count(Math.round(state.host_capacity))} sheets/min host`);
  $("line-status").classList.toggle("running", running);
  $("line-status").classList.toggle("fault", latest?.decision === "FAULT");
  $("line-status").lastElementChild.textContent = running ? "Line running" : latest?.decision === "FAULT" ? "Fault hold" : "Line paused";
  $("run").disabled = running || sourceList.length === 0;
  $("pause").disabled = !running;
  $("mobile-run").disabled = $("run").disabled;
  $("mobile-run").hidden = running;
  $("mobile-pause").disabled = !running;
  $("mobile-pause").hidden = !running;
  const runLabel = state.total ? "Resume inspection" : "Start inspection";
  text("run-label", runLabel);
  text("mobile-run", runLabel);
  if (state.frame && $("frame").getAttribute("src") !== state.frame) $("frame").src = state.frame;
  $("frame").hidden = !state.frame;
  $("frame-empty").hidden = Boolean(state.frame);
  text("frame-label", state.frame_label || "No frame");
  text("frame-id", latest ? `${latest.sheet_id} · ${latest.mode} · ${latest.model_name}` : "Camera preview");
  $("decision-row").dataset.tone = latest?.decision.toLowerCase() || "";
  text("decision", latest?.decision || "Awaiting inspection");
  text("destination", latest?.sort_bin || "Start the line to score this sheet.");
  text("score-label", latest?.model_name === "Shot-blast quality" ? "Peak treatment score" : "Peak defect score");
  text("peak", percent(latest?.peak));
  $("peak").title = "Uncalibrated sigmoid of the model logit";
  $("queue").replaceChildren(...(sourceList.length ? sourceList.map((source) => element("li", source.name))
    : [element("li", "No sources selected")]));
  text("source-note", state.settings.model === "shotblast"
    ? "SteelBlastQC V1 · Ruzavina et al. · CC BY 4.0"
    : "Synthetic steel surface images");
  renderTileState();
  renderFlow();
  renderEvents("recent-events", state.history.slice(0, 3));
  if (latest?.error) showNotice(latest.error);
}

function table(columns, rows) {
  const wrapper = element("div", null, "table-wrap");
  const body = element("table");
  const header = body.createTHead().insertRow();
  columns.forEach((label) => {
    const th = element("th", label);
    th.scope = "col";
    header.append(th);
  });
  const contents = body.createTBody();
  for (const cells of rows) {
    const row = contents.insertRow();
    for (const cell of cells) {
      const td = row.insertCell();
      if (cell instanceof Node) td.append(cell);
      else td.textContent = cell;
    }
  }
  wrapper.append(body);
  return wrapper;
}

function renderEvents(target, events) {
  const localTime = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const rows = events.map((event) => {
    const tag = element("span", event.decision, "tag");
    tag.dataset.tone = event.decision.toLowerCase();
    return [localTime.format(new Date(event.timestamp)), event.source, tag, event.sort_bin, event.mode,
      event.model_name, count(event.cycles), event.sheet_id];
  });
  $(target).replaceChildren(rows.length
    ? table(["Local time", "Source", "Decision", "Destination", "Backend", "Model", "Cycles", "Sheet ID"], rows)
    : element("p", "No matching inspections in this run.", "empty"));
}

function renderHistory() {
  const filter = $("history-filter").value;
  renderEvents("all-events", state.history.filter((item) => !filter || item.decision === filter));
}

function panel(title, ...children) {
  const article = element("article", null, "panel");
  const header = element("header", null, "panel-head");
  header.append(element("h2", title));
  const body = element("div", null, "report-body");
  body.append(...children);
  article.append(header, body);
  return article;
}

function metrics(items) {
  const grid = element("div", null, "summary-grid report-metrics");
  for (const [label, value, context] of items) {
    const card = element("article", null, "summary");
    card.append(element("span", label), element("strong", value));
    if (context) card.append(element("small", context));
    grid.append(card);
  }
  return grid;
}

function renderHardware() {
  const latest = state.latest;
  const cycles = latest?.cycles;
  const mean = cycles == null ? "—" : count(Math.round(cycles / latest.tiles.length));
  const latency = cycles == null ? "—" : `${(cycles / metadata.clock_hz * 1e6).toFixed(2)} µs`;
  const timing = metrics([
    ["Cycles / tile", mean], ["Cycles / sheet", count(cycles)],
    ["Simulated sheet latency", latency], ["MACs / sheet", cycles == null ? "—" : count(metadata.macs * latest.tiles.length)],
  ]);
  const available = metadata.modes.includes("RTL");
  $("verify").disabled = !available || pendingVerification;
  const acceleration = panel("Accelerator timing", timing, element("p", cycles == null
    ? (available ? "Run an RTL inspection to measure timing." : "Icarus Verilog is unavailable.")
    : `Testbench: ${metadata.clock_hz / 1e6} MHz. Host processing time: ${(latest.wall_seconds * 1000).toFixed(1)} ms.`));
  const stack = element("div", null, "report-stack");
  stack.append(acceleration);
  const verification = reports?.verification;
  const verificationBody = [element("p", verifiedTiles != null
    ? `Verified ${count(verifiedTiles)} tiles in this session.`
    : verification ? `${verification.status} · ${count(verification.tiles)} tiles · ${count(verification.activations)} bit-exact activation checks`
      : "Run verification to generate a waveform and comparison report.")];
  if (verification) {
    verificationBody.push(table(["Test case", "Tiles", "Activations", "Cycles / tile", "Injected stalls"],
      verification.cases.map((row) => [row.case, count(row.tiles), count(row.activations),
        count(row.cycles_per_tile), count(row.injected_stalls_per_tile)])));
  }
  const downloads = element("div", null, "downloads");
  for (const [key, label] of Object.entries({
    waveform: "Download waveform (VCD)", verification: "Download verification JSON", report: "Download engineering report",
  })) {
    if (!reports?.downloads?.[key]) continue;
    const link = element("a", label, "button secondary");
    link.href = "/api/download/" + key;
    downloads.append(link);
  }
  verificationBody.push(downloads);
  stack.append(panel("Golden-model verification", ...verificationBody));
  const synthesis = reports?.synthesis;
  if (synthesis) {
    stack.append(panel(synthesis.target, metrics([
      ["Logic LUTs", count(synthesis.lut_count)], ["Flip-flops", count(synthesis.flip_flops)],
      ["DSPs", count(synthesis.dsp)], ["Distributed RAM", count(synthesis.distributed_ram)],
    ]), element("p", "Yosys post-synthesis counts. Physical timing and power are unavailable.")));
  } else if (reports) {
    stack.append(panel("FPGA resource mapping", element("p", "Synthesis report unavailable.")));
  }
  $("hardware-content").replaceChildren(stack);
}

function renderPerformance() {
  const stack = element("div", null, "report-stack");
  const synthetic = reports?.metrics;
  if (synthetic) {
    const { fp32, int8 } = synthetic;
    const fields = { accuracy: "Accuracy", precision: "Precision", recall: "Recall", f1: "F1",
                     false_positive_rate: "False-positive rate", false_negative_rate: "False-negative rate" };
    const delta = 100 * (int8.accuracy - fp32.accuracy);
    const signedDelta = `${delta >= 0 ? "+" : ""}${delta.toFixed(2)} pp`;
    const matrices = [fp32, int8].map((model, i) => [i ? "INT8" : "FP32", ...model.confusion_matrix.flat().map(count)]);
    stack.append(panel("Synthetic defects",
      element("p", `${count(synthetic.test_tiles)} held-out tiles · ${count(synthetic.splits.test)} sheets · zero-logit threshold`),
      metrics([["FP32 accuracy", percent(fp32.accuracy, 2)], ["INT8 accuracy", percent(int8.accuracy, 2), signedDelta],
        ["INT8 defect recall", percent(int8.recall, 2)], ["Test tiles", count(synthetic.test_tiles)]]),
      table(["Metric", "FP32", "INT8"], Object.entries(fields).map(([key, label]) =>
        [label, percent(fp32[key], 2), percent(int8[key], 2)])),
      table(["Confusion matrix", "True normal", "False defect", "Missed defect", "True defect"], matrices),
      table(["Defect texture", "Tiles", "FP32 recall", "INT8 recall"], Object.entries(synthetic.defects).map(([key, row]) =>
        [key, count(row.support), percent(row.fp32_recall, 2), percent(row.int8_recall, 2)]))));
  } else {
    stack.append(panel("Synthetic defects", element("p", "Model evaluation report unavailable.")));
  }
  const { real, audit } = reports || {};
  if (real || audit) {
    const children = [];
    if (real) children.push(metrics([
      ["Real pilot accuracy", percent(real.int8_rtl.accuracy, 2)], ["Real pilot recall", percent(real.int8_rtl.recall, 2)],
      ["Test crops", count(real.split_images.test)], ["Held-out photo groups", count(real.source_photo_groups.test)],
    ]), element("p", "Real pilot uses a source-photo grouped split and image-level labels."));
    if (audit) children.push(element("p", `Frozen synthetic model on ${audit.original_images} real crops: ${percent(audit.binary_at_zero.accuracy, 2)} accuracy and ${percent(audit.binary_at_zero.false_positive_rate, 2)} false positives.`));
    const dataset = element("a", "SteelBlastQC V1 · Ruzavina et al. · CC BY 4.0", "muted");
    dataset.href = "https://doi.org/10.34894/EKZNN0";
    children.push(dataset);
    stack.append(panel("Real steel images", ...children));
  }
  $("performance-content").replaceChildren(stack);
}

async function loadReports() {
  reports = await api("reports");
  if (page === "hardware") renderHardware();
  if (page === "performance") renderPerformance();
}

function navigate() {
  const hash = location.hash.slice(1);
  page = Object.hasOwn(pages, hash) ? hash : "overview";
  for (const [key, title] of Object.entries(pages)) {
    $(key).hidden = key !== page;
    const link = document.querySelector(`[data-page="${key}"]`);
    if (key === page) {
      link.setAttribute("aria-current", "page");
      text("crumb", title);
    } else link.removeAttribute("aria-current");
  }
  if (!state) return;
  if (page === "history") renderHistory();
  if (page === "hardware") renderHardware();
  if (page === "hardware" || page === "performance") loadReports().catch((error) => showNotice(error.message));
}

function command(action, fields = {}) {
  return enqueue(async () => {
    showNotice();
    update(await api("control", { action, ...fields }), action === "settings");
  });
}

function settings() {
  return {
    model: $("model").value, mode: document.querySelector("input[name=mode]:checked")?.value,
    speed: Number($("speed").value), accept: Number($("accept").value), reject: Number($("reject").value),
  };
}

function showSources() {
  const list = $("source-options");
  for (const old of list.querySelectorAll("label")) old.remove();
  for (const { id, name } of state.sources) {
    const label = element("label");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.value = id;
    checkbox.checked = state.settings.selected.includes(id);
    label.append(checkbox, element("span", name));
    list.append(label);
  }
}

$("run").addEventListener("click", () => command("start"));
$("pause").addEventListener("click", () => command("pause"));
$("mobile-run").addEventListener("click", () => command("start"));
$("mobile-pause").addEventListener("click", () => command("pause"));
$("reset").addEventListener("click", () => command("reset"));
$("grid-toggle").addEventListener("click", (event) => {
  const show = $("tiles").hidden;
  $("tiles").hidden = !show;
  event.currentTarget.setAttribute("aria-pressed", String(show));
  if (state) renderTileState();
});
$("history-filter").addEventListener("change", () => state && renderHistory());
document.querySelectorAll("[data-setting]").forEach((input) => {
  input.addEventListener("input", syncOutputs);
  input.addEventListener("change", () => state && command("settings", settings()));
});
$("open-sources").addEventListener("click", () => {
  if (!state) return;
  showSources();
  $("source-error").hidden = true;
  $("sources-dialog").showModal();
});
$("apply-sources").addEventListener("click", () => {
  const selected = [...$("source-options").querySelectorAll(":checked")].map((input) => input.value);
  command("sources", { selected });
  $("sources-dialog").close();
});
$("upload").addEventListener("change", () => {
  const input = $("upload");
  if (!input.files.length) return;
  const form = new FormData();
  form.append("image", input.files[0]);
  input.value = "";
  $("source-error").hidden = true;
  const pending = [...$("source-options").querySelectorAll(":checked")].map((item) => item.value);
  enqueue(async () => {
    update(await api("upload", form));
    showSources();
    for (const checkbox of $("source-options").querySelectorAll("input")) {
      checkbox.checked = checkbox.value === "upload" || pending.includes(checkbox.value);
    }
  }, (message) => {
    text("source-error", message);
    $("source-error").hidden = false;
  });
});
$("verify").addEventListener("click", async () => {
  pendingVerification = true;
  showNotice();
  text("verify", "Verifying…");
  renderHardware();
  try {
    const result = await api("verify", {});
    verifiedTiles = result.tiles;
    await loadReports();
  } catch (error) {
    showNotice(error.message);
  } finally {
    pendingVerification = false;
    text("verify", "Run RTL verification");
    renderHardware();
  }
});
window.addEventListener("hashchange", navigate);
setInterval(renderFlow, 125);

try {
  const initial = await api("state");
  metadata = initial;
  setOptions($("model"), metadata.models);
  update(initial, true);
  navigate();
} catch (error) {
  showNotice(error.message);
  text("line-status", "Simulator unavailable");
  navigate();
}
