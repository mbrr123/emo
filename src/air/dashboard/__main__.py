"""Launch the EMOTE live screen: ``python -m air.dashboard [--port 8501]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Launch the Streamlit screen on localhost and open the browser."""
    ap = argparse.ArgumentParser(prog="python -m air.dashboard")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    from streamlit.web import cli as stcli

    app = Path(__file__).with_name("live.py")
    sys.argv = ["streamlit", "run", str(app), "--server.port", str(a.port),
                "--server.headless", "true" if a.no_browser else "false",
                "--server.address", "localhost", "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", "--theme.base", "light"]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
