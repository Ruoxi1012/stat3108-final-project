# Bark Beyond Identity web demo

The [public demo](https://ruoxi1012.github.io/stat3108-final-project/) is
published with GitHub Pages. It runs the frozen AVES-bio arousal and
ExtraTrees valence models in the browser. The first analysis downloads
approximately 200 MB of model files, and the recording stays on the device.

Before affect prediction, a separate pretrained YAMNet sound check looks for a
dog vocalization. A clear non-dog result skips arousal/valence; ambiguous clips
show "Dog sound not confirmed." Cat/cow messages are shown only when those
classes dominate the detector. This is a fallible screening model, not a
guaranteed species identifier. The browser loads the roughly 16 MB detector
before downloading the larger affect models. Results and false rejections are
documented in [the gate evaluation](../results/dog_audio_gate/README.md).

## Run locally

From the project root, activate the Python environment from the
[code setup](../code/README.md). Use the existing AVES-bio weights, config, and
fitted model bundle described in the [final model setup](../results/final_model/README.md).
On a fresh checkout, regenerate the AVES and richer-acoustic run records from
the local audit manifest before fitting the bundle. Pass their `run.json` paths
to `final_model.py train` using `--aves-run` and `--improved-run`, since the
shipped run records refer to the original checkout's manifest.

Before loading any ML frameworks or serving the app, check the checkout and
local files:

```bash
python code/demo_check.py --profile source
python -m pip install -r requirements-gate.txt
python code/fetch_dog_gate.py
python code/demo_check.py --profile demo
python code/web_demo.py
```

The demo check reports missing dependencies, missing local assets, unresolved
Git LFS pointers, and AVES weight/config checksum mismatches. Its `--bundle`,
`--model`, and `--config` options accept the same paths as the server. It does
not load the fitted bundle, verify a public tunnel, or prove a prediction works.
Once the server starts, visit `http://127.0.0.1:8765/health` (expect
`{"status":"ready"}`), then upload an approved local WAV and verify that both
outputs have `research_output_only` status. A checkout without local trained
assets must build them first; do not call the source-only check a model demo.


Open `http://127.0.0.1:8765`. Choose Siberian Husky or Shiba Inu, click
**Start recording**, and grant microphone access if prompted. Click **Stop &
analyze** to send the clip automatically. The browser also stops and sends
after 15 seconds. For a saved recording or a blocked microphone, open
**Upload a WAV instead**, choose a WAV up to 15 seconds and 8 MB, and click
**Analyze recording**.

The browser converts microphone audio to 16 kHz mono WAV. The server handles
each clip in memory and applies the existing AVES-bio and ExtraTrees heads.
The displayed scores are uncalibrated. Microphone access requires HTTPS
for the public site. Local loopback also supports recording.

The local server requires the sound detector and never falls back to affect-only
analysis if the detector fails. `--dog-gate-dir` accepts a separately stored,
checksum-matching detector directory.

## Rebuild the public demo

The Pages workflow stages the shared frontend with `prepare_pages.py` and
downloads the checksum-pinned browser model package from GitHub Releases.
It also retrieves checksum-pinned YAMNet assets through `code/fetch_dog_gate.py`
into `_site/dog-gate`, keeping the Apache-2.0 license alongside the model.
`python code/export_browser_demo.py --output PATH` regenerates the model
assets from the fitted bundle and existing AVES-bio weights. The exporter
requires ONNX in addition to the project environment.

The exported AVES-bio encoder uses weights by
[Earth Species Project](https://github.com/earthspecies/aves) under the
MIT license. The deployment package includes the license text.

## Share a temporary local preview

While the model server is running, launch Cloudflare's
[Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
from a separate terminal with the official `cloudflared` binary:

```bash
cloudflared tunnel --url http://127.0.0.1:8765
```

Share the HTTPS address printed by the tunnel. Anyone with the link can use
the demo. The link expires when the tunnel process stops and a new tunnel
gets a new URL. The host computer needs to stay awake and connected. Uploaded
audio travels through Cloudflare to the host computer. Stop the tunnel and
the Python server with Ctrl-C when the demo ends.

The presentation and report link to the repository's
[Live demo section](https://github.com/Ruoxi1012/stat3108-final-project#live-demo),
which points to the public Pages site.
