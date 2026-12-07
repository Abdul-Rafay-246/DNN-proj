"""Render the local architecture drawings. Requires the Graphviz `dot` executable."""
from pathlib import Path
import shutil
import subprocess


def main():
    dot = shutil.which("dot")
    if dot is None:
        raise SystemExit("Graphviz 'dot' is required to regenerate these diagrams.")
    folder = Path(__file__).resolve().parent
    sources = sorted(folder.glob("*.dot"))
    if not sources:
        raise SystemExit("No architecture DOT files found.")
    for source in sources:
        for extension in ("svg", "png"):
            subprocess.run(
                [dot, "-T" + extension, "-Gdpi=140", str(source),
                 "-o", str(source.with_suffix("." + extension))],
                check=True,
            )
        print(source.stem + ": SVG + PNG")


if __name__ == "__main__":
    main()
