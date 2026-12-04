"use strict";

const pyodideCdn = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
const ortCdn = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
let runtime;
let affectModels;

async function asset(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Missing browser asset: ${path}`);
  return response;
}

async function loadModels() {
  importScripts(`${pyodideCdn}pyodide.js`, `${ortCdn}ort.wasm.min.js`, "./dog-audio-gate.js");
  ort.env.wasm.wasmPaths = ortCdn;
  ort.env.wasm.numThreads = 1;
  const [python, detector, gateLabels, policy, acoustic, analysis] = await Promise.all([
    loadPyodide({ indexURL: pyodideCdn }),
    ort.InferenceSession.create("./dog-gate/yamnet.onnx", { executionProviders: ["wasm"] }),
    asset("./dog-gate/labels.json").then((response) => response.json()),
    asset("./dog-gate-policy.json").then((response) => response.json()),
    asset("./models/acoustic.py").then((response) => response.text()),
    asset("./browser-analysis.py").then((response) => response.text()),
  ]);
  await python.loadPackage("scipy");
  python.runPython(acoustic + "\n" + analysis);
  return { python, detector, gateLabels, policy };
}

async function loadAffectModels(python) {
  const [session, labels, trees] = await Promise.all([
    ort.InferenceSession.create("./models/arousal.onnx", { executionProviders: ["wasm"] }),
    asset("./models/model.json").then((response) => response.json()),
    asset("./models/valence.npz").then((response) => response.arrayBuffer()),
  ]);
  python.FS.writeFile("/valence.npz", new Uint8Array(trees));
  python.runPython("initialize_valence()");
  return { session, labels };
}

function classify(labels, scores) {
  let best = 0;
  for (let index = 1; index < labels.length; index++) {
    if (scores[index] > scores[best]) best = index;
  }
  return {
    prediction: labels[best],
    score_distribution: Object.fromEntries(labels.map((label, index) => [label, scores[index]])),
  };
}

self.onmessage = async ({ data: { wav, breed } }) => {
  if (!runtime) {
    postMessage({ status: "Loading the dog-sound check. Keep this tab open…" });
    try {
      runtime = await loadModels();
    } catch (error) {
      console.error(error);
      postMessage({ error: "Could not load the dog-sound check. Analysis was not run. Check your connection and try again.", restart: true });
      return;
    }
  }

  postMessage({ status: "Analyzing your recording in this browser…" });
  const { python, detector, gateLabels, policy } = runtime;
  python.FS.writeFile("/clip.wav", new Uint8Array(wav));
  python.globals.set("selected_breed", breed);
  try {
    const validation = python.runPython("decode_for_browser(selected_breed)");
    if (validation) {
      postMessage({ error: validation, restart: false });
      return;
    }
    postMessage({ status: "Checking for a dog vocalization…" });
    const waveform = python.globals.get("audio");
    const fullSamples = Float32Array.from(waveform.toJs());
    waveform.destroy();
    const detected = await detector.run({ waveform: new ort.Tensor("float32", fullSamples, [fullSamples.length]) });
    const audioCheck = DogAudioGate.decide(detected.output_0.data, gateLabels, policy);
    if (audioCheck.status !== "dog_detected") {
      postMessage({ result: { status: audioCheck.status, audio_check: audioCheck,
        recording: { seconds: fullSamples.length / 16000 }, predictions: {} } });
      return;
    }
    postMessage({ status: "Dog vocalization detected. Loading the affect models…" });
    if (!affectModels) {
      // A failed load must be retryable; never cache a rejected promise.
      affectModels = await loadAffectModels(python);
    }
    const { session, labels } = affectModels;
    const clip = python.globals.get("arousal_audio");
    const samples = clip.toJs();
    clip.destroy();
    const breedInput = breed === "husky" ? [1, 0] : [0, 1];
    const { scores } = await session.run({
      waveform: new ort.Tensor("float32", samples, [1, samples.length]),
      breed: new ort.Tensor("float32", Float32Array.from(breedInput), [1, 2]),
    });
    const valence = JSON.parse(python.runPython("predict_valence_json(selected_breed)"));
    postMessage({ result: {
      status: "analyzed", audio_check: audioCheck,
      recording: { seconds: valence.seconds },
      predictions: {
        arousal: classify(labels.arousal, scores.data),
        valence: classify(labels.valence, valence.scores),
      },
    } });
  } catch (error) {
    console.error(error);
    postMessage({ error: "This recording could not be analyzed. Try another clip.", restart: false });
  } finally {
    python.FS.unlink("/clip.wav");
    python.runPython("audio = arousal_audio = None");
  }
};
