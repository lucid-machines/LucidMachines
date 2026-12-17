"""Hardware-aware PyTorch provisioning. No third-party imports before installation."""
from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path


def smi(*args: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True,
                              timeout=6, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def cuda_channels(driver: str, capabilities: str, choice: str) -> list[str]:
    ceiling = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", driver)
    devices = [tuple(map(int, pair)) for pair in re.findall(r"(\d+)\.(\d+)", capabilities)]
    if not devices or not ceiling:
        raise RuntimeError("Cannot read NVIDIA compute capability or driver CUDA support. Check nvidia-smi.")
    maximum = tuple(map(int, ceiling.groups()))
    # Blackwell needs 12.8 or later; CUDA 13 drops pre-Turing devices.
    minimum = (12, 8) if max(devices) >= (10, 0) else (11, 8)
    channels = []
    for v in ((13, 2), (13, 0), (12, 8), (12, 6), (12, 4), (12, 1), (11, 8)):
        if v > maximum or v < minimum or (min(devices) < (7, 5) and v > (12, 6)):
            continue
        if choice in ("auto", f"{v[0]}.{v[1]}"):
            channels.append(f"cu{v[0]}{v[1]}")
    if not channels:
        raise RuntimeError(f"No compatible CUDA wheel for {devices}, driver limit {maximum}, choice {choice}. "
                           "Update the driver, select a compatible GPU or explicitly choose cpu.")
    return channels


def target(choice: str) -> str:
    if choice == "cpu":
        return "cpu"
    if choice != "auto" or smi("--list-gpus").strip():
        return "cuda"
    if platform.system() == "Linux" and (shutil.which("rocm-smi") or Path("/opt/rocm").exists()):
        return "rocm"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mps"
    return "cpu"


PROBE = """
import sys, torch
target, choice = sys.argv[1:]
device = 'cuda' if target == 'rocm' else target
if target == 'cuda':
    if not torch.version.cuda or choice not in ('auto', torch.version.cuda):
        sys.exit(1)
if target == 'rocm' and not torch.version.hip:
    sys.exit(1)
if choice == 'cpu' and (torch.version.cuda or torch.version.hip):
    sys.exit(1)
if target == 'cpu' and choice == 'auto' and (torch.version.cuda or torch.version.hip):
    sys.exit('GPU build installed but no driver detected. Check drivers before repair.')
for i in range(torch.cuda.device_count() if device == 'cuda' else 1):
    x = torch.ones((4,4), device=f'cuda:{i}' if device == 'cuda' else device)
    if (x @ x)[0,0].item() != 4:
        sys.exit(1)
if device == 'cuda' and not torch.cuda.device_count():
    sys.exit(1)
print('Verified', target, torch.__version__, torch.version.cuda or torch.version.hip or '')
"""


def probe(python, backend, choice):
    return subprocess.run([str(python), "-c", PROBE, backend, choice],
                          capture_output=True, text=True, timeout=60)


def provision(python, choice="auto", log=print):
    backend = target(choice)
    existing = probe(python, backend, choice)
    if existing.returncode == 0:
        log(existing.stdout.strip())
        return
    if "GPU build installed but no driver" in existing.stderr:
        raise RuntimeError(existing.stderr.strip())
    if backend == "cuda":
        channels = cuda_channels(smi(), smi("--query-gpu=compute_cap", "--format=csv,noheader"), choice)
    elif backend == "rocm":
        release = Path("/opt/rocm/.info/version")
        match = re.match(r"(\d+\.\d+)", release.read_text()) if release.is_file() else None
        if not match:
            raise RuntimeError("Cannot identify ROCm version. Install a matching PyTorch build and retry.")
        channels = ["rocm" + match.group(1)]
    else:
        channels = [backend]
    for channel in channels:
        log(f"Checking {channel} wheels for {python}")
        index = [] if channel == "mps" else ["--index-url", f"https://download.pytorch.org/whl/{channel}"]
        cmd = [str(python), "-m", "pip", "install", "--only-binary=:all:", "--force-reinstall",
               "torch", "torchvision", *index]
        # Resolve against the actual interpreter before changing any installed package.
        if subprocess.run([*cmd, "--dry-run", "--quiet"]).returncode:
            continue
        subprocess.run(cmd, check=True)
        result = probe(python, backend, choice)
        if result.returncode:
            raise RuntimeError(f"{channel} failed a tensor operation: {result.stderr[-500:]}")
        log(result.stdout.strip())
        return
    raise RuntimeError(f"No installable {backend} wheel for this driver and Python. Checked {channels}.")
