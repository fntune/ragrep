#!/usr/bin/env python3
"""Check the packaged app's authenticated service without printing credentials."""
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

root = Path(os.environ.get("RAGREP_DATA_DIR", str(Path.home() / "Library/Application Support/Ragrep")))
deadline = time.monotonic() + 45
last_error = "The host has not published a connection."
while time.monotonic() < deadline:
    try:
        connection = json.loads((root / "macos-connection.json").read_text())
        address = connection["address"].rstrip("/")
        parsed = urlparse(address)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The service discovery address is not loopback HTTP.")
        request = Request(address + "/v1/sources", headers={"Authorization": "Bearer " + connection["token"]})
        with urlopen(request, timeout=2) as response:
            result = json.load(response)
        if not isinstance(result.get("sources"), list) or not isinstance(result.get("plugins"), list):
            raise ValueError("The knowledge service returned an unexpected source contract.")
        print("Ragrep's authenticated knowledge service is ready.")
        break
    except (OSError, ValueError, KeyError) as error:
        last_error = str(error)
        time.sleep(0.5)
else:
    raise SystemExit("Ragrep did not become ready: " + last_error)
