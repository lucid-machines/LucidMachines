"""Native Desktop Launcher for Polysom Studio."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
# Let the desktop shell load /healthz and the UI while the active checkpoint
# streams from disk; the API gates on restore completion.
os.environ.setdefault("LUCID_MACHINES_DEFER_STARTUP_RESTORE", "1")
if sys.platform == "win32":
    # On Windows WDDM, expandable_segments:True triggers internal assertion failures
    # in CUDACachingAllocator.cpp:487 (!handles_.at(i)) when allocations expand or page to host memory.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(_stream, "reconfigure"):
                _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lucid_machines.desktop import launch_desktop_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Polysom Studio Launcher")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind Studio on (default: 8000)")
    parser.add_argument(
        "--browser", action="store_true", help="Launch directly in default web browser instead of desktop window"
    )
    parser.add_argument(
        "--native-host",
        action="store_true",
        help="Start the backend for the native Windows desktop host without opening a browser window",
    )
    parser.add_argument(
        "--use-wsl",
        action="store_true",
        help="Explicitly allow the non-native Windows launcher to use a CUDA-enabled WSL backend",
    )
    args = parser.parse_args()

    launch_desktop_app(port=args.port, use_browser=args.browser, native_host=args.native_host, allow_wsl=args.use_wsl)
