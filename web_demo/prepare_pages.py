"""Assemble the GitHub Pages edition of the demo from the shared frontend."""

import argparse
from pathlib import Path
from shutil import copy2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("styles.css", "app.js", "browser-client.js", "browser-worker.js", "browser-analysis.py"):
        copy2(source / name, args.output / name)
    html = (source / "index.html").read_text()
    html = html.replace(
        "<!-- Browser inference script inserted for GitHub Pages. -->",
        '<script src="./browser-client.js" defer></script>',
    ).replace(
        "The server processes each clip in memory and discards it after analysis.",
        "The first analysis downloads the models (about 200 MB). Your audio stays in this browser.",
    )
    (args.output / "index.html").write_text(html)


if __name__ == "__main__":
    main()
