"""Package entrypoint for `python3 -m nonattention.watchdog`."""
from __future__ import annotations

from nonattention.watchdog.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
