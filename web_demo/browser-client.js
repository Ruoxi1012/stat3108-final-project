"use strict";

let predictionWorker;

window.predictBarkInBrowser = async (file, breed, updateStatus) => {
  const wav = await file.arrayBuffer();
  if (!predictionWorker) predictionWorker = new Worker("./browser-worker.js");
  const worker = predictionWorker;

  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => fail("The model took too long to load. Try again on a faster connection."), 180000);
    function cleanup() {
      clearTimeout(timer);
      worker.onmessage = null;
      worker.onerror = null;
    }
    function fail(message, restart = true) {
      cleanup();
      if (restart) {
        worker.terminate();
        predictionWorker = null;
      }
      reject(new Error(message));
    }
    worker.onerror = () => fail("Could not start the browser model. Try refreshing the page.");
    worker.onmessage = ({ data }) => {
      if (data.status) {
        updateStatus(data.status);
      } else if (data.error) {
        fail(data.error, data.restart);
      } else {
        cleanup();
        resolve(data.result);
      }
    };
    worker.postMessage({ wav, breed }, [wav]);
  });
};
