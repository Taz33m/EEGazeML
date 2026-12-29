"""Start the local synthetic signal explorer and its API."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.api.app import app, main

server = app

if __name__ == "__main__":
    main()
