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


def detect_install_mode() -> str:
    root = Path(__file__).resolve().parents[1]
    if (root / ".git").exists():
        return "git"
    if (root / "pyproject.toml").exists():
        return "source"
    return "wheel"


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
    return dict(
        current=__version__,
        latest=latest,
        available=available,
        install_mode=detect_install_mode(),
        release=f"{RELEASES}/tag/{tag}",
        wheel=wheel,
    )


def _rebuild_native_if_present(root: Path) -> bool:
    builder = root / "csrc" / "build_native.py"
    if not builder.is_file():
        return False
    try:
        res = subprocess.run(
            [sys.executable, str(builder)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install_update(info: dict, *, force: bool = False) -> dict:
    if not info.get("available") and not force:
        return {"updated": False, "method": detect_install_mode(), "native_rebuilt": False}
    root = Path(__file__).resolve().parents[1]
    mode = detect_install_mode()
    if mode == "git":
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
        )
        if status.stdout.strip():
            raise RuntimeError(
                "Local tracked changes exist in this Git checkout. Commit or stash them before updating."
            )
        subprocess.run(["git", "pull", "--ff-only"], cwd=str(root), check=True)
        native_rebuilt = _rebuild_native_if_present(root)
        return {"updated": True, "method": "git", "native_rebuilt": native_rebuilt}
    if mode == "source":
        raise RuntimeError("Source checkout without .git metadata: update from your repository or reinstall.")
    if not info.get("wheel"):
        raise RuntimeError("No verified universal wheel for this release. Installation skipped.")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"]
    if force:
        cmd.extend(["--force-reinstall", "--no-deps"])
    cmd.append(info["wheel"])
    subprocess.run(cmd, check=True)
    return {"updated": True, "method": "wheel", "native_rebuilt": False}


def notify(callback) -> None:
    if os.environ.get("LUCID_NO_UPDATE_CHECK") or os.environ.get("LUCID_MACHINES_TESTING"):
        return
    try:
        info = check_update()
        if info["available"]:
            callback(info["latest"])
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Offline startup must remain usable.
