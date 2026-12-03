"use strict";

const pyodideCdn = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
const ortCdn = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
let runtime;

async function asset(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Missing browser asset: ${path}`);
  return response;
}

async function loadModels() {
  importScripts(`${pyodideCdn}pyodide.js`, `${ortCdn}ort.wasm.min.js`);
  ort.env.wasm.wasmPaths = ortCdn;
  ort.env.wasm.numThreads = 1;
  const [python, session, labels, acoustic, analysis, trees] = await Promise.all([
    loadPyodide({ indexURL: pyodideCdn }),
    ort.InferenceSession.create("./models/arousal.onnx", { executionProviders: ["wasm"] }),
    asset("./models/model.json").then((response) => response.json()),
    asset("./models/acoustic.py").then((response) => response.text()),
    asset("./browser-analysis.py").then((response) => response.text()),
    asset("./models/valence.npz").then((response) => response.arrayBuffer()),
  ]);
  await python.loadPackage("scipy");
  python.FS.writeFile("/valence.npz", new Uint8Array(trees));
  python.runPython(acoustic + "\n" + analysis);
  return { python, session, labels };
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
    postMessage({ status: "Loading the models for the first time. Keep this tab open…" });
    try {
      runtime = await loadModels();
    } catch (error) {
      console.error(error);
      postMessage({ error: "Could not load the browser models. Check your connection and try again.", restart: true });
      return;
    }
  }

  postMessage({ status: "Analyzing your recording in this browser…" });
  const { python, session, labels } = runtime;
  python.FS.writeFile("/clip.wav", new Uint8Array(wav));
  python.globals.set("selected_breed", breed);
  try {
    const validation = python.runPython("decode_for_browser(selected_breed)");
    if (validation) {
      postMessage({ error: validation, restart: false });
      return;
    }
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
