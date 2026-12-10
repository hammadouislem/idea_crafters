"""Build the source-code zip for submission (src/, tests/, Makefile, requirements.txt, README.md)."""
from __future__ import annotations

import zipfile

from . import config

INCLUDE = ["src", "tests", "Makefile", "requirements.txt", "README.md"]


def main() -> None:
    out = config.ROOT / "idea_crafters_source.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = config.ROOT / item
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
            for f in files:
                z.write(f, f.relative_to(config.ROOT))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
