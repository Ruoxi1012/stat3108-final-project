"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("recording");
const breed = byId("breed");
const button = byId("analyze");
const recordButton = byId("record-toggle");
const recordLabel = byId("record-label");
const recordHint = byId("record-hint");
const recordTimer = byId("record-timer");
const uploadOptions = byId("upload-options");
const status = byId("status");
const errorBox = byId("error");
const drop = byId("drop-zone");
const preview = byId("preview");
const player = byId("player");
const canvas = byId("waveform");
const cards = [...document.querySelectorAll("[data-target]")];
const maxBytes = 8 * 1024 * 1024;
const maxSeconds = 15;
const recordingRate = 16000;
const Decoder = window.OfflineAudioContext || window.webkitOfflineAudioContext;
const canRecord = Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder && Decoder);

let selectedFile = null;
let previewUrl = null;
let previewSamples = null;
let phase = "idle";
let recording = null;
let needsAnalysis = false;

function setError(message = "") {
  errorBox.textContent = message;
  errorBox.hidden = !message;
}

function updateControls() {
  const recordingNow = phase === "recording";
  const idle = phase === "idle";
  breed.disabled = fileInput.disabled = !idle;
  button.hidden = !selectedFile || !needsAnalysis;
  button.disabled = !idle || !selectedFile || !breed.value;
  button.textContent = phase === "analyzing" ? "Analyzing…" : "Analyze recording";
  recordButton.disabled = !recordingNow && (!idle || !canRecord || !breed.value);
  recordButton.dataset.recording = String(recordingNow);
  recordTimer.hidden = !recordingNow;
  recordLabel.textContent = ({
    idle: "Start recording", opening: "Waiting for microphone…", recording: "Stop & analyze",
    preparing: "Preparing recording…", analyzing: "Analyzing…",
  })[phase];
  recordHint.textContent = !canRecord
    ? "Microphone recording is unavailable here. You can upload a WAV instead."
    : recordingNow ? "Tap again to analyze the clip. Recording stops automatically at 15 seconds."
      : breed.value ? "Tap to start. Analysis begins when you stop recording."
        : "Choose a breed to start recording.";
}

function clearResults(message) {
  status.textContent = message;
  byId("audio-check").hidden = true;
  document.querySelector(".interpretation").hidden = false;
  for (const card of cards) {
    card.hidden = false;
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

function selectFile(file, label = null) {
  setError();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  previewSamples = null;
  preview.hidden = true;
  player.removeAttribute("src");
  player.load();
  selectedFile = null;
  needsAnalysis = false;
  byId("file-name").textContent = "Choose a WAV file";
  clearResults("Choose a recording and breed to get started.");

  if (file && (!file.name.toLowerCase().endsWith(".wav") || !file.size || file.size > maxBytes)) {
    fileInput.value = "";
    setError("Choose a non-empty .wav file up to 8 MB.");
  } else if (file) {
    selectedFile = file;
    needsAnalysis = true;
    byId("file-name").textContent = label ? "Choose a WAV file" : file.name;
    byId("preview-label").textContent = label || file.name;
    previewUrl = URL.createObjectURL(file);
    player.src = previewUrl;
    preview.hidden = false;
    drawWaveform();
    void loadWaveform(file, previewUrl);
    clearResults(breed.value ? "Ready to analyze your recording." : "Select the breed to continue.");
  }
  updateControls();
}

function encodeMonoWav(audio) {
  const sampleCount = Math.min(audio.length, recordingRate * maxSeconds);
  if (sampleCount < recordingRate / 4) throw new Error("Try recording for at least a quarter of a second.");
  const bytes = new ArrayBuffer(44 + 2 * sampleCount);
  const wav = new DataView(bytes);
  const writeTag = (offset, tag) => {
    for (let index = 0; index < tag.length; index++) wav.setUint8(offset + index, tag.charCodeAt(index));
  };
  writeTag(0, "RIFF");
  wav.setUint32(4, bytes.byteLength - 8, true);
  writeTag(8, "WAVE");
  writeTag(12, "fmt ");
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true); // Linear PCM.
  wav.setUint16(22, 1, true); // One channel.
  wav.setUint32(24, recordingRate, true);
  wav.setUint32(28, recordingRate * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  writeTag(36, "data");
  wav.setUint32(40, sampleCount * 2, true);
  const channels = Array.from({ length: audio.numberOfChannels }, (_, index) => audio.getChannelData(index));
  for (let index = 0; index < sampleCount; index++) {
    let sample = 0;
    for (const channel of channels) sample += channel[index];
    sample = Math.max(-1, Math.min(1, sample / channels.length));
    wav.setInt16(44 + 2 * index, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new File([bytes], "microphone-recording.wav", { type: "audio/wav" });
}

function releaseMicrophone(session) {
  clearTimeout(session.limit);
  clearInterval(session.clock);
  session.stream?.getTracks().forEach((track) => track.stop());
}

function micError(message, session) {
  releaseMicrophone(session);
  if (recording !== session) return;
  recording = null;
  phase = "idle";
  clearResults("Record a clip or upload a WAV to try again.");
  setError(message);
  updateControls();
}

function stopRecording(session) {
  if (recording !== session || phase !== "recording") return;
  phase = "preparing";
  clearTimeout(session.limit);
  clearInterval(session.clock);
  status.textContent = "Preparing your recording…";
  updateControls();
  if (session.recorder.state !== "inactive") session.recorder.stop();
}

async function finishRecording(session) {
  releaseMicrophone(session);
  if (recording !== session) return;
  phase = "preparing";
  status.textContent = "Preparing your recording…";
  updateControls();
  try {
    const clip = new Blob(session.chunks, { type: session.recorder.mimeType });
    if (!clip.size) throw new Error("The microphone did not return any audio.");
    const decoder = new Decoder(1, 1, recordingRate);
    const decoded = await decoder.decodeAudioData(await clip.arrayBuffer());
    if (recording !== session) return;
    const wav = encodeMonoWav(decoded);
    recording = null;
    phase = "idle";
    selectFile(wav, "Microphone recording");
    await analyze();
  } catch (error) {
    micError(error.name === "EncodingError" ? "This recording could not be decoded. Try again or upload a WAV." : error.message, session);
  }
}

async function startRecording() {
  if (!canRecord || !breed.value || phase !== "idle") return;
  const session = { chunks: [] };
  recording = session;
  phase = "opening";
  fileInput.value = "";
  selectFile(null);
  status.textContent = "Waiting for microphone permission…";
  try {
    session.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    if (recording !== session) {
      releaseMicrophone(session);
      return;
    }
    const recorder = new MediaRecorder(session.stream);
    session.recorder = recorder;
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) session.chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => { void finishRecording(session); }, { once: true });
    recorder.addEventListener("error", () => micError("Recording stopped unexpectedly. Please try again.", session), { once: true });
    recorder.start();
    phase = "recording";
    status.textContent = "Recording…";
    recordTimer.textContent = "0:00";
    const started = performance.now();
    session.clock = setInterval(() => {
      const seconds = Math.min(maxSeconds, Math.floor((performance.now() - started) / 1000));
      recordTimer.textContent = `0:${String(seconds).padStart(2, "0")}`;
    }, 100);
    session.limit = setTimeout(() => stopRecording(session), maxSeconds * 1000);
    updateControls();
  } catch (error) {
    let message = "Could not start recording. Try again or upload a WAV.";
    if (error.name === "NotAllowedError") message = "Microphone access was blocked. Allow it in your browser or upload a WAV.";
    if (error.name === "NotFoundError") message = "No microphone was found. Connect one or upload a WAV.";
    micError(message, session);
  }
}

function displayResults(result) {
  const check = result.audio_check;
  if (!check || !["dog_detected", "non_dog", "uncertain"].includes(check.status)) {
    throw new Error("The dog-sound check did not finish. Please reload and try again.");
  }
  byId("audio-check").hidden = false;
  byId("audio-check-title").textContent = ({ dog_detected: "Dog vocalization detected",
    non_dog: "Not a dog vocalization", uncertain: "Dog sound not confirmed" })[check.status];
  byId("audio-check-message").textContent = check.message;
  if (check.status !== "dog_detected") {
    for (const card of cards) {
      card.hidden = true;
      card.querySelector(".prediction").textContent = "—";
      card.querySelector(".scores").replaceChildren();
    }
    document.querySelector(".interpretation").hidden = true;
    status.textContent = "Affect analysis skipped. Try another recording of one dog.";
    return;
  }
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
  needsAnalysis = Boolean(selectedFile);
  clearResults(selectedFile && breed.value ? "Ready to analyze your recording." : "Choose a breed and record or upload a clip.");
  updateControls();
});
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (phase === "idle") drop.classList.add("dragging");
});
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("dragging");
  if (phase !== "idle" || !event.dataTransfer.files.length) return;
  fileInput.value = "";
  selectFile(event.dataTransfer.files[0]);
});
if (window.ResizeObserver) new ResizeObserver(drawWaveform).observe(canvas);

async function requestServerPrediction(file, dogBreed) {
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), 45000);
  try {
    const response = await fetch(`/api/predict?breed=${encodeURIComponent(dogBreed)}`, {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: file,
      signal: timeout.signal,
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || "The demo is temporarily unavailable.");
    return result;
  } finally {
    clearTimeout(timer);
  }
}

async function analyze() {
  if (phase !== "idle" || !selectedFile || !breed.value) return;
  setError();
  clearResults("Analyzing your recording…");
  phase = "analyzing";
  updateControls();
  try {
    const predict = window.predictBarkInBrowser || requestServerPrediction;
    const result = await predict(selectedFile, breed.value, (message) => {
      status.textContent = message;
    });
    displayResults(result);
    needsAnalysis = false;
  } catch (error) {
    clearResults("Analysis could not finish.");
    setError(error.name === "AbortError" ? "The analysis took too long. Try again." : error.message);
  } finally {
    phase = "idle";
    updateControls();
  }
}

recordButton.addEventListener("click", () => {
  if (phase === "recording") stopRecording(recording);
  else {
    uploadOptions.open = false;
    void startRecording();
  }
});
byId("analysis-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void analyze();
});
window.addEventListener("pagehide", () => {
  if (!recording) return;
  releaseMicrophone(recording);
  recording = null;
  phase = "idle";
  clearResults("Choose a breed and record or upload a clip.");
  updateControls();
});
updateControls();
