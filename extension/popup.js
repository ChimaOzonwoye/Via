const SERVER = "http://localhost:5000";

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const serverDown = document.getElementById("server-down");
const noStreetview = document.getElementById("no-streetview");
const captureArea = document.getElementById("capture-area");
const scanBtn = document.getElementById("scan-btn");
const resetBtn = document.getElementById("reset-btn");
const captureHint = document.getElementById("capture-hint");

let parsedLocation = null;
let pointA = null;
let pointB = null;

// Parse Street View parameters from a Google Maps URL.
function parseStreetViewUrl(url) {
  const coordMatch = url.match(/@(-?\d+\.\d+),(-?\d+\.\d+)/);
  const headingMatch = url.match(/([\d.]+)h/);
  const tiltMatch = url.match(/([\d.]+)t/);
  const isSV = url.includes(",3a,");

  if (!coordMatch || !isSV) return null;

  const lat = parseFloat(coordMatch[1]);
  const lng = parseFloat(coordMatch[2]);
  const heading = headingMatch ? parseFloat(headingMatch[1]) : 0;
  const tilt = tiltMatch ? parseFloat(tiltMatch[1]) : 90;
  const pitch = -(90 - tilt); // negative = look down for the thumbnail endpoint

  return { lat, lng, heading, pitch };
}

async function checkServer() {
  try {
    const resp = await fetch(`${SERVER}/health`, { signal: AbortSignal.timeout(3000) });
    const data = await resp.json();
    return data.status === "ok";
  } catch {
    return false;
  }
}

async function getCurrentTabUrl() {
  return new Promise((resolve) => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      resolve(tabs[0]?.url || "");
    });
  });
}

function loadPoints() {
  return new Promise((resolve) => {
    chrome.storage.local.get(["viaPointA", "viaPointB"], (data) => {
      resolve({ a: data.viaPointA || null, b: data.viaPointB || null });
    });
  });
}

function savePoints() {
  chrome.storage.local.set({ viaPointA: pointA, viaPointB: pointB });
}

function renderPoint(key, point) {
  const row = document.getElementById(`point-${key}-row`);
  const coords = document.getElementById(`point-${key}-coords`);
  if (point) {
    row.classList.add("captured");
    coords.textContent = `${point.lat.toFixed(6)}, ${point.lng.toFixed(6)}`;
  } else {
    row.classList.remove("captured");
    coords.textContent = "Not captured yet";
  }
}

function renderState() {
  renderPoint("a", pointA);
  renderPoint("b", pointB);
  scanBtn.disabled = !(pointA && pointB);
  resetBtn.classList.toggle("hidden", !pointA && !pointB);

  if (!pointA && !pointB) {
    captureHint.textContent =
      "Walk to one end of the block in Street View and capture point A. " +
      "Then walk to the other end and capture point B.";
  } else if (pointA && !pointB) {
    captureHint.textContent =
      "Point A captured. Walk to the other end of the block, then capture point B.";
  } else if (pointA && pointB) {
    captureHint.textContent = "Both ends captured. Ready to scan.";
  } else {
    captureHint.textContent =
      "Point B captured. Walk to the other end of the block, then capture point A.";
  }
}

function capture(key) {
  if (!parsedLocation) return;
  const point = {
    lat: parsedLocation.lat,
    lng: parsedLocation.lng,
    heading: parsedLocation.heading,
    pitch: parsedLocation.pitch,
  };
  if (key === "a") pointA = point;
  else pointB = point;
  savePoints();
  renderState();
}

document.getElementById("capture-a").addEventListener("click", () => capture("a"));
document.getElementById("capture-b").addEventListener("click", () => capture("b"));

resetBtn.addEventListener("click", () => {
  pointA = null;
  pointB = null;
  savePoints();
  renderState();
});

scanBtn.addEventListener("click", () => {
  const params = new URLSearchParams({
    alat: pointA.lat,
    alng: pointA.lng,
    apitch: pointA.pitch,
    blat: pointB.lat,
    blng: pointB.lng,
  });
  chrome.tabs.create({
    url: chrome.runtime.getURL(`analysis.html?${params.toString()}`),
  });
});

async function init() {
  const serverOk = await checkServer();

  if (!serverOk) {
    statusDot.className = "dot dot-err";
    statusText.textContent = "Not running";
    serverDown.classList.remove("hidden");
    return;
  }

  statusDot.className = "dot dot-ok";
  statusText.textContent = "Ready";

  const stored = await loadPoints();
  pointA = stored.a;
  pointB = stored.b;

  const url = await getCurrentTabUrl();
  parsedLocation = parseStreetViewUrl(url);

  captureArea.classList.remove("hidden");
  if (!parsedLocation) {
    noStreetview.classList.remove("hidden");
    document.getElementById("capture-a").disabled = true;
    document.getElementById("capture-b").disabled = true;
  }

  renderState();
}

init();
