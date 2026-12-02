"""Allow invoking the CLI via `python -m pdftoqa`."""

from __future__ import annotations

from pdftoqa.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
