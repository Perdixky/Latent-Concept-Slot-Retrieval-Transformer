"""Compatibility entrypoint for LCSlot training."""

from __future__ import annotations

from lcslot.cli import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
