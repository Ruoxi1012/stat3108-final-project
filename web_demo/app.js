"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("recording");
const breed = byId("breed");
const button = byId("analyze");
const status = byId("status");
const errorBox = byId("error");
const drop = byId("drop-zone");
const preview = byId("preview");
const player = byId("player");
const canvas = byId("waveform");
const cards = [...document.querySelectorAll("[data-target]")];
const maxBytes = 8 * 1024 * 1024;

let selectedFile = null;
let previewUrl = null;
let previewSamples = null;
let busy = false;

function setError(message = "") {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function updateButton() {
  button.disabled = busy || !selectedFile || !breed.value;
  button.textContent = busy ? "Analyzing…" : "Analyze recording";
}

function clearResults(message) {
  status.textContent = message;
  for (const card of cards) {
    card.querySelector(".prediction").textContent = "—";
    card.querySelector(".scores").replaceChildren();
  }
}

function drawWaveform() {
  const width = Math.floor(canvas.clientWidth);
  if (!width) return;
  const height = canvas.clientHeight;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.strokeStyle = "#9dbbad";
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();
  if (!previewSamples) return;
  ctx.strokeStyle = "#307655";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  const pixelsPerBar = 3;
  const count = Math.ceil(width / pixelsPerBar);
  const samplesPerBar = Math.max(1, Math.floor(previewSamples.length / count));
  for (let index = 0; index < count; index++) {
    const start = index * samplesPerBar;
    const end = Math.min(start + samplesPerBar, previewSamples.length);
    let peak = 0;
    for (let pos = start; pos < end; pos++) peak = Math.max(peak, Math.abs(previewSamples[pos]));
    const amplitude = Math.min(1, peak) * height * 0.46;
    const x = index * pixelsPerBar + 0.5;
    ctx.moveTo(x, height / 2 - amplitude);
    ctx.lineTo(x, height / 2 + amplitude);
  }
  ctx.stroke();
}

async function loadWaveform(file, url) {
  const Audio = window.AudioContext || window.webkitAudioContext;
  if (!Audio) return;
  let context;
  try {
    context = new Audio();
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    if (previewUrl === url) {
      previewSamples = decoded.getChannelData(0);
      drawWaveform();
    }
  } catch {
    // The server supports additional WAV formats beyond the browser decoder.
  } finally {
    if (context) await context.close();
  }
}

function selectFile(file) {
  setError();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewSamples = null;
  preview.hidden = true;
  player.removeAttribute("src");
  player.load();
  selectedFile = null;
  byId("file-name").textContent = "Choose a WAV file";
  clearResults("Choose a recording and breed to get started.");

  if (file && (!file.name.toLowerCase().endsWith(".wav") || !file.size || file.size > maxBytes)) {
    fileInput.value = "";
    setError("Choose a non-empty .wav file up to 8 MB.");
  } else if (file) {
    selectedFile = file;
    byId("file-name").textContent = file.name;
    previewUrl = URL.createObjectURL(file);
    player.src = previewUrl;
    preview.hidden = false;
    drawWaveform();
    void loadWaveform(file, previewUrl);
    clearResults(breed.value ? "Ready to analyze your recording." : "Select the breed to continue.");
  }
  updateButton();
}

function displayResults(result) {
  for (const card of cards) {
    const target = card.dataset.target;
    const prediction = result.predictions[target];
    card.querySelector(".prediction").textContent = prediction.prediction;
    const scores = card.querySelector(".scores");
    for (const [label, value] of Object.entries(prediction.score_distribution)) {
      const row = document.createElement("div");
      row.className = "score";
      const name = document.createElement("span");
      name.textContent = label;
      const bar = document.createElement("progress");
      bar.max = 1;
      bar.value = value;
      bar.setAttribute("aria-label", `${target} score for ${label}`);
      const number = document.createElement("output");
      number.textContent = value.toFixed(2);
      row.append(name, bar, number);
      scores.append(row);
    }
  }
  status.textContent = `Analyzed ${result.recording.seconds} s · ${breed.selectedOptions[0].textContent}`;
}

fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
breed.addEventListener("change", () => {
  setError();
  clearResults(selectedFile && breed.value ? "Ready to analyze your recording." : "Choose a recording and breed to get started.");
  updateButton();
});
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) drop.classList.add("dragging");
});
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("dragging");
  if (busy || !event.dataTransfer.files.length) return;
  fileInput.value = "";
  selectFile(event.dataTransfer.files[0]);
});
new ResizeObserver(drawWaveform).observe(canvas);

byId("analysis-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (button.disabled) return;
  setError();
  clearResults("Analyzing your recording…");
  busy = true;
  fileInput.disabled = breed.disabled = true;
  updateButton();
  try {
    const response = await fetch(`/api/predict?breed=${encodeURIComponent(breed.value)}`, {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: selectedFile,
      signal: AbortSignal.timeout(45000),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || "The demo is temporarily unavailable.");
    displayResults(result);
  } catch (error) {
    clearResults("Analysis could not finish.");
    setError(error.name === "TimeoutError" ? "The analysis took too long. Try again." : error.message);
  } finally {
    busy = fileInput.disabled = breed.disabled = false;
    updateButton();
  }
});
