# Bark Beyond Identity web demo

From the project root, activate the Python environment from the
[code setup](../code/README.md). Use the existing AVES-bio weights, config, and
fitted model bundle described in the [final model setup](../results/final_model/README.md).
On a fresh checkout, regenerate the AVES and richer-acoustic run records from
the local audit manifest before fitting the bundle. Pass their `run.json` paths
to `final_model.py train` using `--aves-run` and `--improved-run`, since the
shipped run records refer to the original checkout's manifest.

```bash
python code/web_demo.py
```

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

## Share a temporary demo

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

When the tunnel address changes, update the direct link in the repository's
[Live demo section](https://github.com/Ruoxi1012/stat3108-final-project#live-demo).
The presentation and report link to that section.
