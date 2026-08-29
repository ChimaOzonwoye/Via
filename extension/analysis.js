const SERVER = "http://localhost:5000";

const params = new URLSearchParams(window.location.search);
const POINT_A = {
  lat: parseFloat(params.get("alat")),
  lng: parseFloat(params.get("alng")),
  pitch: parseFloat(params.get("apitch")) || 0,
};
const POINT_B = {
  lat: parseFloat(params.get("blat")),
  lng: parseFloat(params.get("blng")),
};

const THUMB_W = 400;
const THUMB_H = 200;

// ── State ──
let blockData = null;
let units = [];
let pointsNoImagery = [];
let pointIncluded = {};
let sideEnabled = { left: true, right: true };
let engineReady = false;
let serverReady = false;

let records = [];
let _runController = null;
let _runCancelled = false;
let _running = false;
let _alignGeneration = 0;

// Adjust modal state
let adjustUnit = null;
let adjustWhich = null;
let adjustDh = 0;
let adjustDp = 0;

// Crop modal state
let cropUnit = null;
let cropTemp = null;
let _cropDrawing = false;
let _cropStart = null;

const $ = (id) => document.getElementById(id);

function thumbnailUrl(panoId, heading, pitch, w = THUMB_W, h = THUMB_H) {
  return `${SERVER}/thumbnail?pano_id=${encodeURIComponent(panoId)}` +
    `&heading=${heading}&pitch=${pitch}&w=${w}&h=${h}`;
}

function yearOf(date) {
  return String(date || "").slice(0, 4);
}

function compassName(deg) {
  const names = ["north", "northeast", "east", "southeast",
    "south", "southwest", "west", "northwest"];
  return names[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

const VERDICT_LABELS = {
  improved: "Improved",
  same: "No clear change",
  declined: "Declined",
  cannot_assess: "Cannot assess",
};

const TRAJECTORY_LABELS = {
  improving: "Improving",
  declining: "Declining",
  stable: "Stable",
  insufficient_data: "Not enough data",
};

function showToast(msg) {
  const toast = $("toast");
  toast.textContent = msg;
  toast.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => toast.classList.add("hidden"), 2600);
}

// ── Wizard navigation ──
function goToStep(step) {
  [1, 2, 3].forEach((s) => {
    $(`step-${s}`).classList.toggle("hidden", s !== step);
  });
  document.querySelectorAll(".step-dot").forEach((dot) => {
    const s = parseInt(dot.dataset.step);
    dot.classList.remove("active", "completed");
    if (s === step) dot.classList.add("active");
    else if (s < step) dot.classList.add("completed");
  });
  window.scrollTo(0, 0);
}

// ── Step 1 ──
async function checkHealth() {
  try {
    const resp = await fetch(`${SERVER}/health`, {
      signal: AbortSignal.timeout(4000),
    });
    const data = await resp.json();
    serverReady = data.status === "ok";
    engineReady = data.ollama === "connected" && !!data.model;

    $("server-dot").className = "dot dot-ok";
    $("server-text").textContent = "Local program running";

    if (engineReady) {
      $("engine-dot").className = "dot dot-ok";
      $("engine-text").textContent = `Vision model ready (${data.model})`;
    } else {
      $("engine-dot").className = "dot dot-warn";
      $("engine-text").textContent = data.ollama !== "connected"
        ? "Vision model engine not running"
        : "Vision model not installed";
      $("engine-error").classList.remove("hidden");
      if (data.ollama === "connected") {
        $("engine-error-detail").textContent =
          "The model is not installed. In a terminal, run: ollama pull gemma3:4b. " +
          "Then reload this page.";
      }
    }

    if (data.demo) $("demo-banner").classList.remove("hidden");
    $("btn-find-points").disabled = !serverReady;
  } catch {
    serverReady = false;
    $("server-dot").className = "dot dot-err";
    $("server-text").textContent = "Local program not running";
    $("engine-dot").className = "dot";
    $("engine-text").textContent = "Waiting for the local program";
    $("server-error").classList.remove("hidden");
  }
}

// ── Step 2: sampling ──
async function findSamplePoints() {
  const btn = $("btn-find-points");
  btn.disabled = true;
  btn.textContent = "Finding sample points...";
  try {
    const resp = await fetch(`${SERVER}/sample-block`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        a: { lat: POINT_A.lat, lon: POINT_A.lng },
        b: { lat: POINT_B.lat, lon: POINT_B.lng },
      }),
    });
    blockData = await resp.json();
    if (blockData.error) throw new Error(blockData.error);
  } catch (e) {
    btn.textContent = "Find sample points";
    btn.disabled = false;
    $("server-error").classList.remove("hidden");
    $("server-error").innerHTML =
      "<p><strong>Could not map the block.</strong></p>" +
      `<p>${escapeHtml(e.message || "The local program did not respond.")}</p>`;
    return;
  }

  buildUnits();
  renderSideLabels();
  renderSampleSummary();
  renderPoints();
  $("timeline-toggle-group").classList.toggle(
    "hidden", !units.some((u) => u.spanYears >= 10 && u.middle));
  btn.textContent = "Find sample points";
  btn.disabled = false;
  goToStep(2);
  startAlignment();
}

function buildUnits() {
  units = [];
  pointsNoImagery = [];
  pointIncluded = {};

  blockData.points.forEach((pt) => {
    pointIncluded[pt.index] = true;
    if (!pt.has_imagery) {
      pointsNoImagery.push(pt);
      return;
    }
    ["left", "right"].forEach((side) => {
      const yearEarly = yearOf(pt.earliest.date);
      const yearLate = yearOf(pt.latest.date);
      units.push({
        id: `p${pt.index}-${side}`,
        pointIndex: pt.index,
        side,
        lat: pt.lat,
        lon: pt.lon,
        earliest: pt.earliest,
        latest: pt.latest,
        middle: pt.middle || null,
        yearEarly,
        yearLate,
        spanYears: (parseInt(yearLate) || 0) - (parseInt(yearEarly) || 0),
        angles: {
          early: { heading: pt.sides[side], pitch: 0 },
          late: { heading: pt.sides[side], pitch: 0 },
          // Stays null until the middle panorama is aligned on its own.
          // The late angles are never a valid substitute here: the middle
          // camera sits somewhere else and would frame a different wall.
          middle: null,
        },
        aligned: false,
        ssim: null,
        lowAlignment: false,
        ssimMiddle: null,
        lowAlignmentMiddle: false,
        manuallyAdjusted: false,
        crop: null,
      });
    });
  });
}

function renderSideLabels() {
  // Each point gets its own side headings, so a block that bends has no
  // single compass direction to name. Only offer the hint when the whole
  // block runs one way.
  const points = blockData.points;
  const bearings = points.map((p) => p.bearing);
  const bends = bearings.some(
    (b) => Math.abs(((b - bearings[0] + 180) % 360) - 180) > 15);

  ["left", "right"].forEach((side) => {
    $(`side-${side}-heading`).textContent = bends
      ? ""
      : ` (facing ${compassName(points[0].sides[side])})`;
  });
}

function renderSampleSummary() {
  const total = blockData.points.length;
  const withImagery = total - pointsNoImagery.length;
  const meters = Math.round(blockData.distance_m);
  const spacing = Math.round(blockData.interval_m);

  let text = blockData.geometry === "route"
    ? `Via followed the street for about ${meters} meters and placed ` +
      `${total} sample points along it, one every ${spacing} meters. `
    : `Via could not look up the shape of this street, so it measured a ` +
      `straight line about ${meters} meters long and placed ${total} ` +
      `sample points along it, one every ${spacing} meters. If the block ` +
      `bends, some points may sit off the street. `;

  text += withImagery === total
    ? "All of them have historical imagery."
    : `${withImagery} of them have historical imagery.`;
  text += " Uncheck any point you want to skip, and use " +
    "“Focus on one building” to point the comparison at a specific frontage.";
  $("sample-summary").textContent = text;
}

function escapeHtml(s) {
  const div = document.createElement("div");
  div.textContent = String(s);
  return div.innerHTML;
}

function unitsForPoint(index) {
  return units.filter((u) => u.pointIndex === index);
}

function renderPoints() {
  const container = $("points-container");
  container.innerHTML = "";

  blockData.points.forEach((pt) => {
    const card = document.createElement("div");
    card.className = "point-card";
    card.id = `point-card-${pt.index}`;

    if (!pt.has_imagery) {
      card.classList.add("no-imagery");
      card.innerHTML = `
        <div class="point-card-header">
          <div class="point-card-title">
            <h3>Point ${pt.index + 1}</h3>
            <span class="point-meta">${pt.lat.toFixed(6)}, ${pt.lon.toFixed(6)}</span>
          </div>
        </div>
        <p class="no-imagery-msg">No historical imagery is available at this
        point. It will be listed in the report as not assessable.</p>`;
      container.appendChild(card);
      return;
    }

    const nYears = pt.panoramas.length;
    const header = document.createElement("div");
    header.className = "point-card-header";
    header.innerHTML = `
      <div class="point-card-title">
        <h3>Point ${pt.index + 1}</h3>
        <span class="point-meta">${pt.lat.toFixed(6)}, ${pt.lon.toFixed(6)}
          &middot; imagery ${escapeHtml(pt.earliest.date)} to
          ${escapeHtml(pt.latest.date)} (${nYears} captures)</span>
      </div>`;

    const skip = document.createElement("label");
    skip.className = "toggle";
    const skipInput = document.createElement("input");
    skipInput.type = "checkbox";
    skipInput.checked = pointIncluded[pt.index];
    skipInput.addEventListener("change", () => {
      pointIncluded[pt.index] = skipInput.checked;
      card.classList.toggle("excluded", !skipInput.checked);
    });
    const skipText = document.createElement("span");
    skipText.textContent = "Include this point";
    skip.appendChild(skipInput);
    skip.appendChild(skipText);
    header.appendChild(skip);
    card.appendChild(header);

    unitsForPoint(pt.index).forEach((unit) => {
      card.appendChild(buildSideRow(unit));
    });

    container.appendChild(card);
  });
}

function buildSideRow(unit) {
  const row = document.createElement("div");
  row.className = "side-row";
  row.id = `side-row-${unit.id}`;
  row.classList.toggle("side-disabled", !sideEnabled[unit.side]);

  const info = document.createElement("div");
  info.className = "side-info";
  info.innerHTML = `
    <span class="side-name">${unit.side === "left" ? "Left" : "Right"} side</span>
    <div class="side-badges" id="badges-${unit.id}"></div>`;
  row.appendChild(info);

  const thumbs = document.createElement("div");
  thumbs.className = "side-thumbs";
  ["early", "late"].forEach((which) => {
    const pano = which === "early" ? unit.earliest : unit.latest;
    const box = document.createElement("div");
    box.className = "thumb-box";
    const img = document.createElement("img");
    img.id = `thumb-${unit.id}-${which}`;
    img.alt = `${which === "early" ? "Oldest" : "Newest"} view, ` +
      `${unit.side} side, point ${unit.pointIndex + 1}`;
    img.loading = "lazy";
    img.classList.add("skeleton");
    img.addEventListener("load", () => img.classList.remove("skeleton"));
    img.src = thumbnailUrl(pano.pano_id,
      unit.angles[which].heading, unit.angles[which].pitch);

    const label = document.createElement("div");
    label.className = "thumb-label";
    const span = document.createElement("span");
    span.textContent = which === "early"
      ? `Oldest: ${pano.date}` : `Newest: ${pano.date}`;
    const adj = document.createElement("button");
    adj.className = "thumb-adjust";
    adj.textContent = "Adjust view";
    adj.addEventListener("click", () => openAdjustModal(unit, which));
    label.appendChild(span);
    label.appendChild(adj);

    box.appendChild(img);
    box.appendChild(label);
    thumbs.appendChild(box);
  });
  row.appendChild(thumbs);

  const actions = document.createElement("div");
  actions.className = "side-actions";
  const focusBtn = document.createElement("button");
  focusBtn.className = "btn btn-secondary btn-sm";
  focusBtn.textContent = "Focus on one building";
  focusBtn.addEventListener("click", () => openCropModal(unit));
  actions.appendChild(focusBtn);
  row.appendChild(actions);

  return row;
}

function refreshUnitBadges(unit) {
  const holder = $(`badges-${unit.id}`);
  if (!holder) return;
  holder.innerHTML = "";
  if (unit.lowAlignment && !unit.manuallyAdjusted) {
    const b = document.createElement("span");
    b.className = "badge badge-warn";
    b.textContent = "Views may not match";
    b.title = "The two years could not be lined up confidently. " +
      "Adjust the views or skip this point.";
    holder.appendChild(b);
  }
  if (unit.crop) {
    const b = document.createElement("span");
    b.className = "badge badge-ok";
    b.textContent = "Focused on one building";
    holder.appendChild(b);
  }
}

function refreshUnitThumb(unit, which) {
  const img = $(`thumb-${unit.id}-${which}`);
  if (!img) return;
  const pano = which === "early" ? unit.earliest : unit.latest;
  img.classList.add("skeleton");
  img.src = thumbnailUrl(pano.pano_id,
    unit.angles[which].heading, unit.angles[which].pitch);
}

// ── Alignment (runs in the background during step 2) ──
async function alignUnit(unit) {
  const resp = await fetch(`${SERVER}/auto-align`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ref_pano_id: unit.latest.pano_id,
      target_pano_id: unit.earliest.pano_id,
      heading: unit.angles.late.heading,
      pitch: unit.angles.late.pitch,
    }),
  });
  const result = await resp.json();
  if (result.error) throw new Error(result.error);
  if (!unit.manuallyAdjusted) {
    unit.angles.early = { heading: result.heading, pitch: result.pitch };
  }
  unit.ssim = result.ssim_score;
  unit.lowAlignment = !!result.low_confidence;
  unit.aligned = true;
}

// Align the middle panorama against the same reference and the same base
// angles the main pair used, so all three years frame the same frontage.
async function alignMiddleUnit(unit) {
  const resp = await fetch(`${SERVER}/auto-align`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ref_pano_id: unit.latest.pano_id,
      target_pano_id: unit.middle.pano_id,
      heading: unit.angles.late.heading,
      pitch: unit.angles.late.pitch,
    }),
  });
  const result = await resp.json();
  if (result.error) throw new Error(result.error);
  unit.angles.middle = { heading: result.heading, pitch: result.pitch };
  unit.ssimMiddle = result.ssim_score;
  unit.lowAlignmentMiddle = !!result.low_confidence;
}

async function startAlignment() {
  const generation = ++_alignGeneration;
  const pending = units.filter((u) => !u.aligned);
  const progress = $("align-progress");
  const progressText = $("align-progress-text");
  progress.classList.remove("hidden");

  for (let i = 0; i < pending.length; i++) {
    if (generation !== _alignGeneration) return;
    progressText.textContent =
      `Matching old and new views: ${i + 1} of ${pending.length}...`;
    try {
      await alignUnit(pending[i]);
      refreshUnitThumb(pending[i], "early");
      refreshUnitBadges(pending[i]);
    } catch {
      // Leave the unit unaligned; the run step will retry it once.
    }
  }
  if (generation === _alignGeneration) progress.classList.add("hidden");
}

// ── Adjust modal ──
function openAdjustModal(unit, which) {
  adjustUnit = unit;
  adjustWhich = which;
  adjustDh = 0;
  adjustDp = 0;
  const pano = which === "early" ? unit.earliest : unit.latest;
  $("adjust-caption").textContent =
    `Point ${unit.pointIndex + 1}, ${unit.side} side, ` +
    `${which === "early" ? "oldest" : "newest"} image (${pano.date}).`;
  $("adjust-heading").value = 0;
  $("adjust-pitch").value = 0;
  $("adjust-heading-val").textContent = "0";
  $("adjust-pitch-val").textContent = "0";
  updateAdjustPreview();
  $("adjust-modal").classList.remove("hidden");
}

function updateAdjustPreview() {
  const pano = adjustWhich === "early" ? adjustUnit.earliest : adjustUnit.latest;
  const base = adjustUnit.angles[adjustWhich];
  $("adjust-preview-img").src = thumbnailUrl(
    pano.pano_id, base.heading + adjustDh, base.pitch + adjustDp, 640, 320);
}

$("adjust-heading").addEventListener("input", (e) => {
  adjustDh = parseFloat(e.target.value);
  $("adjust-heading-val").textContent = adjustDh.toFixed(1);
  updateAdjustPreview();
});
$("adjust-pitch").addEventListener("input", (e) => {
  adjustDp = parseFloat(e.target.value);
  $("adjust-pitch-val").textContent = adjustDp.toFixed(1);
  updateAdjustPreview();
});
$("adjust-reset").addEventListener("click", () => {
  adjustDh = 0;
  adjustDp = 0;
  $("adjust-heading").value = 0;
  $("adjust-pitch").value = 0;
  $("adjust-heading-val").textContent = "0";
  $("adjust-pitch-val").textContent = "0";
  updateAdjustPreview();
});
$("adjust-cancel").addEventListener("click", () => {
  $("adjust-modal").classList.add("hidden");
});
$("adjust-apply").addEventListener("click", () => {
  const base = adjustUnit.angles[adjustWhich];
  adjustUnit.angles[adjustWhich] = {
    heading: base.heading + adjustDh,
    pitch: base.pitch + adjustDp,
  };
  adjustUnit.manuallyAdjusted = true;
  refreshUnitThumb(adjustUnit, adjustWhich);
  refreshUnitBadges(adjustUnit);
  $("adjust-modal").classList.add("hidden");
});

// ── Crop modal ──
function openCropModal(unit) {
  cropUnit = unit;
  cropTemp = unit.crop ? { ...unit.crop } : null;
  const img = $("crop-img");
  img.src = thumbnailUrl(unit.latest.pano_id,
    unit.angles.late.heading, unit.angles.late.pitch, 800, 400);
  img.onload = () => {
    const canvas = $("crop-canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    drawCropOverlay();
  };
  updateCropStatus();
  $("crop-modal").classList.remove("hidden");
}

function getCropCanvasCoords(e) {
  const canvas = $("crop-canvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)),
    y: Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)),
  };
}

$("crop-canvas").addEventListener("mousedown", (e) => {
  _cropDrawing = true;
  _cropStart = getCropCanvasCoords(e);
  cropTemp = null;
});

$("crop-canvas").addEventListener("mousemove", (e) => {
  if (!_cropDrawing || !_cropStart) return;
  const pos = getCropCanvasCoords(e);
  cropTemp = {
    x: Math.min(_cropStart.x, pos.x),
    y: Math.min(_cropStart.y, pos.y),
    w: Math.abs(pos.x - _cropStart.x),
    h: Math.abs(pos.y - _cropStart.y),
  };
  drawCropOverlay();
});

window.addEventListener("mouseup", () => {
  if (!_cropDrawing) return;
  _cropDrawing = false;
  _cropStart = null;
  if (cropTemp && (cropTemp.w < 0.02 || cropTemp.h < 0.02)) {
    cropTemp = null;
  }
  drawCropOverlay();
  updateCropStatus();
});

$("crop-clear").addEventListener("click", () => {
  cropTemp = null;
  drawCropOverlay();
  updateCropStatus();
});

function drawCropOverlay() {
  const canvas = $("crop-canvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!cropTemp) return;

  ctx.fillStyle = "rgba(35, 33, 28, 0.5)";
  ctx.fillRect(0, 0, w, h);
  const rx = cropTemp.x * w;
  const ry = cropTemp.y * h;
  const rw = cropTemp.w * w;
  const rh = cropTemp.h * h;
  ctx.clearRect(rx, ry, rw, rh);
  ctx.strokeStyle = "#2c4a6e";
  ctx.lineWidth = 2;
  ctx.strokeRect(rx, ry, rw, rh);
}

function updateCropStatus() {
  $("crop-status").textContent =
    cropTemp && cropTemp.w >= 0.02 && cropTemp.h >= 0.02
      ? "Area selected. Both years will be compared inside it."
      : "No area selected. The full view will be used.";
}

$("crop-cancel").addEventListener("click", () => {
  $("crop-modal").classList.add("hidden");
});

$("crop-apply").addEventListener("click", () => {
  cropUnit.crop = cropTemp && cropTemp.w >= 0.02 && cropTemp.h >= 0.02
    ? { ...cropTemp } : null;
  refreshUnitBadges(cropUnit);
  $("crop-modal").classList.add("hidden");
});

// ── Step 3: run ──
function activeUnits() {
  return units.filter(
    (u) => pointIncluded[u.pointIndex] && sideEnabled[u.side]);
}

function updateProgress(text, pct) {
  $("progress-text").textContent = text;
  $("progress-bar-fill").style.width = `${Math.round(pct * 100)}%`;
}

async function analyzePairRequest(early, late, crop, signal) {
  const resp = await fetch(`${SERVER}/analyze-pair`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ early, late, crop: crop || undefined }),
    signal,
  });
  const data = await resp.json();
  if (data.error) throw new Error(data.error);
  return data;
}

async function runAnalysis() {
  if (!engineReady) {
    await checkHealth();
  }
  goToStep(3);
  $("cancelled-notice").classList.add("hidden");
  $("engine-run-error").classList.add("hidden");

  if (!engineReady) {
    $("engine-run-error").innerHTML =
      "<p><strong>The vision model is not available.</strong></p>" +
      "<p>Make sure Ollama is running (see the README), then go back and " +
      "try again. On Windows and Mac, open the Ollama app. On Linux, run " +
      "<code>ollama serve</code> in a terminal.</p>";
    $("engine-run-error").classList.remove("hidden");
    $("results-section").classList.remove("hidden");
    return;
  }

  const queue = activeUnits();
  if (queue.length === 0) {
    $("engine-run-error").innerHTML =
      "<p><strong>Nothing to compare.</strong> Every point is either " +
      "skipped or has no imagery. Go back and include at least one point.</p>";
    $("engine-run-error").classList.remove("hidden");
    $("results-section").classList.remove("hidden");
    return;
  }

  _alignGeneration++; // stop any background alignment loop
  _running = true;
  _runCancelled = false;
  _runController = new AbortController();
  records = [];
  $("results-container").innerHTML = "";
  $("results-section").classList.remove("hidden");
  $("analysis-progress").classList.remove("hidden");
  $("save-report-btn").disabled = true;
  renderSummaryPlaceholder();

  const detailed = $("detailed-timeline").checked;

  for (let i = 0; i < queue.length; i++) {
    if (_runCancelled) break;
    const unit = queue[i];
    updateProgress(`Comparing point ${unit.pointIndex + 1} ` +
      `(${unit.side} side): view ${i + 1} of ${queue.length}`, i / queue.length);

    try {
      if (!unit.aligned) {
        try {
          await alignUnit(unit);
        } catch {
          // Proceed with the unaligned view; the record keeps ssim null.
        }
      }
      if (_runCancelled) break;

      const early = {
        pano_id: unit.earliest.pano_id,
        heading: unit.angles.early.heading,
        pitch: unit.angles.early.pitch,
        year: unit.yearEarly,
      };
      const late = {
        pano_id: unit.latest.pano_id,
        heading: unit.angles.late.heading,
        pitch: unit.angles.late.pitch,
        year: unit.yearLate,
      };

      const verdict = await analyzePairRequest(
        early, late, unit.crop, _runController.signal);

      const record = {
        point: unit.pointIndex + 1,
        side: unit.side,
        lat: unit.lat,
        lon: unit.lon,
        ...verdict,
        alignment_score: unit.ssim,
        low_alignment: unit.lowAlignment && !unit.manuallyAdjusted,
        focused_region: !!unit.crop,
        timeline: [],
      };

      if (detailed && unit.middle && unit.spanYears >= 10 && !_runCancelled) {
        let middleAligned = true;
        try {
          await alignMiddleUnit(unit);
        } catch {
          middleAligned = false;
        }

        if (!middleAligned) {
          record.timeline_skipped =
            "the middle year could not be lined up with the other two";
        } else {
          const mid = {
            pano_id: unit.middle.pano_id,
            heading: unit.angles.middle.heading,
            pitch: unit.angles.middle.pitch,
            year: yearOf(unit.middle.date),
          };
          for (const [a, b] of [[early, mid], [mid, late]]) {
            if (_runCancelled) break;
            try {
              const sub = await analyzePairRequest(
                a, b, unit.crop, _runController.signal);
              record.timeline.push({
                year_early: a.year,
                year_late: b.year,
                verdict: sub.verdict,
                confidence: sub.confidence,
                changes_observed: sub.changes_observed,
                low_alignment: unit.lowAlignmentMiddle,
              });
            } catch (err) {
              if (_runCancelled) break;
            }
          }
        }
      }

      records.push(record);
      renderResultCard(record);
      await updateAggregate();
    } catch (err) {
      if (_runCancelled) break;
      const record = {
        point: unit.pointIndex + 1,
        side: unit.side,
        lat: unit.lat,
        lon: unit.lon,
        verdict: "cannot_assess",
        confidence: "low",
        changes_observed: [],
        obstruction: "none",
        obstruction_cause: "comparison failed",
        error: err.message,
        timeline: [],
      };
      records.push(record);
      renderResultCard(record);
      await updateAggregate();
    }
  }

  _running = false;
  _runController = null;
  $("analysis-progress").classList.add("hidden");
  if (_runCancelled) {
    $("cancelled-notice").classList.remove("hidden");
  }
  await updateAggregate();
  $("save-report-btn").disabled = records.length === 0;
}

function cancelAnalysis() {
  _runCancelled = true;
  if (_runController) _runController.abort();
}

$("cancel-btn").addEventListener("click", cancelAnalysis);

// ── Summary ──
let lastAggregate = null;

function renderSummaryPlaceholder() {
  $("summary-trajectory").textContent = "Comparing...";
  $("summary-trajectory").className = "summary-trajectory";
  $("summary-years").textContent = "-";
  $("summary-coverage").textContent = "-";
  $("summary-verdicts").textContent = "-";
  $("coverage-warning").classList.add("hidden");
}

async function updateAggregate() {
  if (records.length === 0) return;
  try {
    const resp = await fetch(`${SERVER}/aggregate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ results: records }),
    });
    lastAggregate = await resp.json();
  } catch {
    return;
  }
  renderSummary(lastAggregate);
}

function renderSummary(agg) {
  const label = TRAJECTORY_LABELS[agg.trajectory] || agg.trajectory;
  const el = $("summary-trajectory");
  el.textContent = label;
  el.className = "summary-trajectory " + ({
    improving: "t-improving",
    declining: "t-declining",
    stable: "t-stable",
    insufficient_data: "t-insufficient",
  }[agg.trajectory] || "");

  $("summary-years").textContent =
    agg.years_earliest && agg.years_latest
      ? `${agg.years_earliest} to ${agg.years_latest}` : "-";
  $("summary-coverage").textContent = `${agg.assessed} of ${agg.total}`;

  const c = agg.counts;
  const parts = [];
  if (c.improved) parts.push(`${c.improved} improved`);
  if (c.declined) parts.push(`${c.declined} declined`);
  if (c.same) parts.push(`${c.same} no clear change`);
  if (c.cannot_assess) parts.push(`${c.cannot_assess} cannot assess`);
  $("summary-verdicts").textContent = parts.join(", ") || "-";

  const warning = $("coverage-warning");
  const problems = [];
  if (agg.not_assessed > 0) {
    const causes = Object.entries(agg.not_assessed_causes || {})
      .map(([cause, n]) => `${n} ${cause}`).join(", ");
    problems.push(`${agg.not_assessed} of ${agg.total} compared views could ` +
      `not be assessed (${causes}).`);
  }
  if (pointsNoImagery.length > 0) {
    problems.push(`${pointsNoImagery.length} sample point` +
      `${pointsNoImagery.length > 1 ? "s" : ""} had no historical imagery ` +
      "and could not be compared at all.");
  }
  if (agg.trajectory === "insufficient_data") {
    problems.push("Fewer than 3 views could be assessed, so no block " +
      "trajectory is reported.");
  }
  if (problems.length) {
    warning.textContent = problems.join(" ");
    warning.classList.remove("hidden");
  } else {
    warning.classList.add("hidden");
  }
}

// ── Result cards ──
function renderResultCard(record) {
  const container = $("results-container");
  const card = document.createElement("div");
  card.className = "result-card";
  if (record.error) card.classList.add("card-error");

  const sideName = record.side === "left" ? "Left" : "Right";
  const verdictLabel = VERDICT_LABELS[record.verdict] || record.verdict;

  const header = document.createElement("div");
  header.className = "result-header";
  header.innerHTML = `
    <div class="result-title">
      <h3>Point ${record.point}, ${sideName.toLowerCase()} side</h3>
      <span class="result-years">${escapeHtml(record.year_early || "?")} vs
        ${escapeHtml(record.year_late || "?")}</span>
    </div>
    <div class="result-badges">
      <span class="verdict-badge verdict-${escapeHtml(record.verdict)}">${escapeHtml(verdictLabel)}</span>
      <span class="confidence-note">${escapeHtml(record.confidence || "low")} confidence</span>
    </div>`;
  card.appendChild(header);

  if (record.low_alignment) {
    const warn = document.createElement("div");
    warn.className = "notice notice-warn";
    warn.textContent = "Views may not match: the two years could not be " +
      "lined up confidently, so this comparison may show different buildings.";
    card.appendChild(warn);
  }

  if (record.error) {
    const err = document.createElement("div");
    err.className = "notice notice-err";
    err.textContent = `This view could not be compared: ${record.error}`;
    card.appendChild(err);
    container.appendChild(card);
    return;
  }

  if (record.image_early_url && record.image_late_url) {
    const imgs = document.createElement("div");
    imgs.className = "result-images";
    [["image_early_url", record.year_early, "Oldest"],
     ["image_late_url", record.year_late, "Newest"]].forEach(
      ([key, year, kind]) => {
        const holder = document.createElement("div");
        holder.className = "result-img";
        const img = document.createElement("img");
        img.src = `${SERVER}${record[key]}`;
        img.alt = `${kind} view of point ${record.point}, ` +
          `${sideName.toLowerCase()} side (${year})`;
        const cap = document.createElement("p");
        cap.className = "result-img-caption";
        cap.textContent = `${kind}: ${year}`;
        holder.appendChild(img);
        holder.appendChild(cap);
        imgs.appendChild(holder);
      });
    card.appendChild(imgs);
  }

  if (record.changes_observed && record.changes_observed.length) {
    const list = document.createElement("ul");
    list.className = "evidence-list";
    record.changes_observed.forEach((c) => {
      const li = document.createElement("li");
      li.textContent = c;
      list.appendChild(li);
    });
    card.appendChild(list);
  }

  const notes = [];
  if (record.obstruction && record.obstruction !== "none") {
    notes.push(`View partly blocked: ${record.obstruction_cause || record.obstruction}.`);
  }
  if (record.downgraded) {
    notes.push(`Adjusted by Via: ${record.downgraded}.`);
  }
  if (record.focused_region) {
    notes.push("Compared inside your focus area only.");
  }
  if (record.timeline_skipped) {
    notes.push(`Detailed timeline skipped: ${record.timeline_skipped}.`);
  }
  if (notes.length) {
    const note = document.createElement("p");
    note.className = "result-note";
    note.textContent = notes.join(" ");
    card.appendChild(note);
  }

  if (record.timeline && record.timeline.length) {
    const detail = document.createElement("div");
    detail.className = "timeline-detail";
    detail.innerHTML =
      `<p class="timeline-detail-title">When did it change?</p>`;
    record.timeline.forEach((t) => {
      const row = document.createElement("div");
      row.className = "timeline-row";
      const badge = document.createElement("span");
      badge.className = `verdict-badge verdict-${t.verdict}`;
      badge.textContent = VERDICT_LABELS[t.verdict] || t.verdict;
      const span = document.createElement("span");
      span.textContent = `${t.year_early} to ${t.year_late}`;
      row.appendChild(span);
      row.appendChild(badge);
      if (t.low_alignment) {
        const warn = document.createElement("span");
        warn.className = "timeline-warn";
        warn.textContent = "views may not match";
        row.appendChild(warn);
      }
      detail.appendChild(row);
    });
    card.appendChild(detail);
  }

  container.appendChild(card);
}

// ── Report export ──
function saveReport() {
  const now = new Date();
  const dateStr = now.toISOString().slice(0, 10);
  const report = {
    tool: "Via",
    generated: now.toISOString(),
    model: lastAggregate ? lastAggregate.model : null,
    prompt_version: lastAggregate ? lastAggregate.prompt_version : null,
    block: {
      a: { lat: POINT_A.lat, lon: POINT_A.lng },
      b: { lat: POINT_B.lat, lon: POINT_B.lng },
      distance_m: blockData ? blockData.distance_m : null,
      bearing: blockData ? blockData.bearing : null,
      sample_interval_m: blockData ? blockData.interval_m : null,
      // "route" if the points followed the street, "straight" if the
      // shape could not be looked up. Worth keeping: it says how much
      // to trust the framing behind every finding below.
      geometry: blockData ? blockData.geometry : null,
    },
    summary: lastAggregate,
    points_without_imagery: pointsNoImagery.map((p) => ({
      point: p.index + 1, lat: p.lat, lon: p.lon,
    })),
    findings: records.map((r) => {
      const { image_early_url, image_late_url, ...rest } = r;
      return rest;
    }),
  };

  const blob = new Blob([JSON.stringify(report, null, 2)],
    { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `via-report-${dateStr}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast("Report saved");
}

$("save-report-btn").addEventListener("click", saveReport);

// ── Cache clearing ──
$("clear-cache-btn").addEventListener("click", async () => {
  const ok = confirm(
    "Delete the temporary street images Via downloaded during this run?\n\n" +
    "Your findings are kept, but result images on this page may stop " +
    "displaying until they are fetched again.");
  if (!ok) return;
  try {
    const resp = await fetch(`${SERVER}/clear-cache`, { method: "POST" });
    const data = await resp.json();
    showToast(`Cached images cleared (${data.files_removed} files)`);
  } catch {
    showToast("Could not reach the local program");
  }
});

// ── Side toggles ──
["left", "right"].forEach((side) => {
  $(`side-${side}`).addEventListener("change", (e) => {
    sideEnabled[side] = e.target.checked;
    document.querySelectorAll(`.side-row`).forEach((row) => {
      if (row.id.endsWith(`-${side}`)) {
        row.classList.toggle("side-disabled", !sideEnabled[side]);
      }
    });
  });
});

// ── Navigation ──
$("btn-find-points").addEventListener("click", findSamplePoints);
$("btn-back-to-1").addEventListener("click", () => {
  _alignGeneration++;
  goToStep(1);
});
$("btn-run").addEventListener("click", runAnalysis);
$("btn-back-to-2").addEventListener("click", () => {
  cancelAnalysis();
  goToStep(2);
  startAlignment();
});

// ── Init ──
function init() {
  $("coord-a").textContent = `${POINT_A.lat.toFixed(6)}, ${POINT_A.lng.toFixed(6)}`;
  $("coord-b").textContent = `${POINT_B.lat.toFixed(6)}, ${POINT_B.lng.toFixed(6)}`;
  goToStep(1);
  checkHealth();
}

init();
