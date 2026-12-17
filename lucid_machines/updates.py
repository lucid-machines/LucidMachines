"""Opt-in installation of stable Lucid Machines releases."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from . import __version__

REPO = "lucid-machines/LucidMachines"
RELEASES = f"https://github.com/{REPO}/releases"


def version(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value):
        raise ValueError("Expected a stable three-part version")
    return tuple(map(int, value.split(".")))


def check_update() -> dict:
    url = f"https://api.github.com/repos/{REPO}/releases/latest"
    with urlopen(Request(url, headers={"User-Agent": "LucidMachines-KCX"}), timeout=6) as response:
        data = json.load(response)
    tag = data.get("tag_name", "")
    if not tag.startswith("v") or data.get("draft") or data.get("prerelease"):
        raise ValueError("Not a stable GitHub release")
    latest = tag[1:]
    available = version(latest) > version(__version__)
    name = f"lucid_machines-{latest}-py3-none-any.whl"
    digest = next((a.get("digest") for a in data["assets"] if a["name"] == name), None)
    wheel = None
    if digest and re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        wheel = f"{RELEASES}/download/{tag}/{name}#sha256={digest[7:]}"
    return dict(current=__version__, latest=latest, available=available,
                release=f"{RELEASES}/tag/{tag}", wheel=wheel)


def install_update(info: dict) -> None:
    if not info["available"]:
        return
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").exists() or (root / ".git").exists():
        raise RuntimeError("Source or bundled install: update through Git or Polysom Studio, not pip.")
    if not info["wheel"]:
        raise RuntimeError("No verified universal wheel for this release. Installation skipped.")
    subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", info["wheel"]], check=True)


def notify(callback) -> None:
    if os.environ.get("LUCID_NO_UPDATE_CHECK") or os.environ.get("LUCID_MACHINES_TESTING"):
        return
    try:
        info = check_update()
        if info["available"]:
            callback(info["latest"])
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Offline startup must remain usable.
