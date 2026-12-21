#!/usr/bin/env python3
"""LucidMachines Studio & AI Engine - Comprehensive Automated Installer.

Cross-platform installer for Windows, Linux, WSL2, and macOS.
Inspects hardware stack, provisions virtual environment, installs optimal
PyTorch wheels with CUDA/ROCm/MPS acceleration, installs Studio IDE dependencies,
creates desktop shortcuts, and verifies installation health.
Support: contact@lucidmachines.co | https://lucidmachines.co
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Reconfigure stdout/stderr for Unicode support on Windows cp1252 consoles
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

INSTALLER_DIR = Path(__file__).resolve().parent
STUDIO_DIR = INSTALLER_DIR.parent
WORKSPACE_ROOT = STUDIO_DIR.parent

# ANSI Colors (disabled if not supported)
USE_COLOR = sys.stdout.isatty() or os.environ.get("TERM") or sys.platform != "win32"
CYAN = "\033[96m" if USE_COLOR else ""
GREEN = "\033[92m" if USE_COLOR else ""
YELLOW = "\033[93m" if USE_COLOR else ""
RED = "\033[91m" if USE_COLOR else ""
BOLD = "\033[1m" if USE_COLOR else ""
DIM = "\033[2m" if USE_COLOR else ""
RESET = "\033[0m" if USE_COLOR else ""


def print_banner() -> None:
    banner = rf"""{CYAN}{BOLD}
================================================================================
              LUCID_MACHINES AI ENGINE & STUDIO RESEARCH IDE (v1.1.1)
================================================================================{RESET}"""
    try:
        print(banner)
    except UnicodeEncodeError:
        print("\n=== LUCID_MACHINES AI ENGINE & STUDIO RESEARCH IDE ===\n")


def log_step(step_num: int, total_steps: int, title: str) -> None:
    print(f"\n{CYAN}{BOLD}[{step_num}/{total_steps}] {title}{RESET}")
    print(f"{DIM}{'-' * 65}{RESET}")


def log_success(msg: str) -> None:
    try:
        print(f" {GREEN}[✓]{RESET} {msg}")
    except UnicodeEncodeError:
        print(f" [OK] {msg}")


def log_info(msg: str) -> None:
    print(f" {CYAN}[i]{RESET} {msg}")


def log_warning(msg: str) -> None:
    print(f" {YELLOW}[!]{RESET} {msg}")


def log_error(msg: str) -> None:
    try:
        print(f" {RED}[✗]{RESET} {msg}")
    except UnicodeEncodeError:
        print(f" [X] {msg}")


# ---------------------------------------------------------------------------
# Hardware & Stack Detection
# ---------------------------------------------------------------------------
class HardwareProfile:
    def __init__(self, skip_wsl: bool = False) -> None:
        self.skip_wsl = skip_wsl
        self.os_type = platform.system()
        self.os_release = platform.release()
        self.arch = platform.machine()
        self.is_windows = self.os_type == "Windows"
        self.is_linux = self.os_type == "Linux"
        self.is_macos = self.os_type == "Darwin"
        self.is_wsl = False

        self.gpu_vendor = "none"
        self.gpu_name = "None (CPU Execution)"
        self.gpu_vram_gb = 0.0
        self.cuda_version: Optional[str] = None
        self.driver_version: Optional[str] = None
        self.has_nvidia = False
        self.has_rocm = False
        self.has_mps = False

        self.wsl_available = False
        self.wsl_has_gpu = False
        self.wsl_python_path: Optional[str] = None

        self._detect_environment()

    def _detect_environment(self) -> None:
        # Check WSL
        if self.is_linux and os.path.exists("/proc/version"):
            try:
                with open("/proc/version", "r", encoding="utf-8") as f:
                    if "microsoft" in f.read().lower():
                        self.is_wsl = True
            except Exception:
                pass

        # Check NVIDIA GPU via nvidia-smi
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if smi.returncode == 0 and smi.stdout.strip():
                parts = [p.strip() for p in smi.stdout.strip().split("\n")[0].split(",")]
                if len(parts) >= 2:
                    self.gpu_name = parts[0]
                    self.gpu_vram_gb = round(float(parts[1]) / 1024, 2)
                    self.has_nvidia = True
                    self.gpu_vendor = "nvidia"
                if len(parts) >= 3:
                    self.driver_version = parts[2]
        except Exception:
            pass

        # Check ROCm on Linux
        if self.is_linux and not self.has_nvidia:
            if shutil.which("rocm-smi") or os.path.exists("/opt/rocm"):
                self.has_rocm = True
                self.gpu_vendor = "amd"
                self.gpu_name = "AMD ROCm GPU"

        # Check Apple Silicon MPS on macOS
        if self.is_macos and self.arch in ("arm64", "aarch64"):
            self.has_mps = True
            self.gpu_vendor = "apple"
            self.gpu_name = f"Apple Silicon ({self.arch}) with Metal (MPS)"

        # On Windows: Check WSL2 availability & GPU access
        skip_wsl = bool(
            getattr(self, "skip_wsl", False)
            or os.environ.get("CI")
            or os.environ.get("GITHUB_ACTIONS")
        )
        if self.is_windows and not skip_wsl:
            try:
                wsl_chk = subprocess.run(
                    ["wsl.exe", "--status"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=5.0,
                )
                if wsl_chk.returncode == 0:
                    self.wsl_available = True
                    # Check if WSL has nvidia-smi
                    wsl_smi = subprocess.run(
                        ["wsl.exe", "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=8.0,
                    )
                    if wsl_smi.returncode == 0 and wsl_smi.stdout.strip():
                        self.wsl_has_gpu = True
                    # Check for existing venv in WSL dynamically via $HOME
                    wsl_cands = [
                        "/root/venvs/lucid_machines/bin/python",
                        "/root/venvs/triune/bin/python",
                    ]
                    home_res = subprocess.run(
                        ["wsl.exe", "-e", "sh", "-c", 'printf "%s" "$HOME"'],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=3.0,
                    )
                    if home_res.returncode == 0 and home_res.stdout.strip():
                        wsl_home = home_res.stdout.strip().rstrip("/")
                        wsl_cands = [
                            f"{wsl_home}/venvs/lucid_machines/bin/python",
                            f"{wsl_home}/venvs/triune/bin/python",
                            *wsl_cands,
                        ]
                    for cand in wsl_cands:
                        r = subprocess.run(
                            ["wsl.exe", "-e", "test", "-f", cand],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=3.0,
                        )
                        if r.returncode == 0:
                            self.wsl_python_path = cand
                            break
                    if not self.wsl_python_path:
                        r = subprocess.run(
                            ["wsl.exe", "which", "python3"],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=3.0,
                        )
                        if r.returncode == 0 and r.stdout.strip():
                            self.wsl_python_path = r.stdout.strip()
            except Exception:
                pass


def run_command(cmd: List[str], cwd: Optional[Path] = None, show_output: bool = True) -> int:
    """Execute a shell command with real-time output streaming."""
    try:
        if show_output:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd) if cwd else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in iter(proc.stdout.readline, ""):
                print(f"  {DIM}│{RESET} {line.rstrip()}")
            proc.wait()
            return proc.returncode
        else:
            res = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
            return res.returncode
    except Exception as exc:
        log_error(f"Command execution error: {exc}")
        return 1


# ---------------------------------------------------------------------------
# Virtual Environment Setup
# ---------------------------------------------------------------------------
def setup_venv(venv_path: Path, python_base: str = sys.executable) -> Tuple[Path, Path]:
    """Create or verify python virtual environment and return (python_bin, pip_bin)."""
    is_win = sys.platform == "win32"
    bin_dir = "Scripts" if is_win else "bin"
    py_name = "python.exe" if is_win else "python"
    pip_name = "pip.exe" if is_win else "pip"

    py_bin = venv_path / bin_dir / py_name
    pip_bin = venv_path / bin_dir / pip_name

    if not py_bin.exists():
        log_info(f"Creating virtual environment at: {venv_path}")
        code = run_command([python_base, "-m", "venv", str(venv_path)], show_output=False)
        if code != 0 or not py_bin.exists():
            log_error(f"Failed to create virtual environment with {python_base}.")
            sys.exit(1)
        log_success("Virtual environment created.")
    else:
        log_success(f"Existing virtual environment found: {venv_path}")

    # Upgrade pip and packaging tools
    log_info("Ensuring packaging tools (pip, setuptools, wheel) are latest...")
    run_command(
        [str(py_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", "--quiet"], show_output=False
    )
    log_success("Packaging tools up to date.")

    return py_bin, pip_bin


# ---------------------------------------------------------------------------
# PyTorch Wheel Selection
# ---------------------------------------------------------------------------
def install_pytorch(py_bin: Path, hw: HardwareProfile, cuda_choice: str = "auto") -> bool:
    # The first install runs before the target environment has the framework.
    sys.path.insert(0, str(WORKSPACE_ROOT))
    try:
        from lucid_machines.runtime_setup import provision
        provision(py_bin, cuda_choice, log_info)
        return True
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        log_error(f"PyTorch setup for {hw.gpu_name} failed: {exc}")
        return False
    finally:
        sys.path.pop(0)


# ---------------------------------------------------------------------------
# Studio Dependencies & Lucid Machines Editable Package
# ---------------------------------------------------------------------------
def install_dependencies(py_bin: Path) -> None:
    """Install Studio UI, API server, and Lucid Machines core framework."""
    log_info("Installing Studio API & UI requirements (FastAPI, Uvicorn, PyWebView, Safetensors)...")
    core_pkgs = [
        "fastapi>=0.100.0",
        "uvicorn>=0.22.0",
        "websockets>=12.0",
        "pywebview>=4.0.0",
        "cryptography>=41.0.0",
        "pydantic>=2.0.0",
        "safetensors>=0.4.0",
        "tokenizers>=0.13.0",
        "datasets>=2.0.0",
        "requests>=2.28.0",
        "httpx>=0.24.0",
        "pyyaml>=6.0",
        "psutil>=5.9.0",
        # BYOK Subscriptions exposes W&B verification and Studio training can
        # log metrics, so this must be present in a normal Studio setup rather
        # than only in the optional CLI training extra.
        "wandb>=0.15.0",
    ]
    # Windows uses the OS Credential Manager API directly, including when the
    # model backend runs in WSL. Python keyring remains required for native
    # Linux/macOS installs that use Secret Service or KWallet.
    if sys.platform != "win32":
        core_pkgs.append("keyring>=25.0.0")
    install_code = run_command([str(py_bin), "-m", "pip", "install", *core_pkgs], show_output=False)
    if install_code != 0:
        raise RuntimeError(
            "Studio dependency installation failed. The setup cannot finish because the API and secure credential storage would be incomplete."
        )
    if sys.platform != "win32":
        keyring_check = run_command(
            [str(py_bin), "-c", "import keyring; assert keyring.get_keyring() is not None"],
            show_output=False,
        )
        if keyring_check != 0:
            raise RuntimeError(
                "Studio setup could not initialize its secure credential storage dependency. Repair the installation and retry."
            )
    log_success("Studio dependencies installed.")

    log_info("Installing Lucid Machines framework in development mode (pip install -e .)...")
    code = run_command([str(py_bin), "-m", "pip", "install", "-e", str(WORKSPACE_ROOT)], show_output=False)
    if code == 0:
        log_success("Lucid Machines framework installed in editable mode.")
    else:
        log_warning("Editable install note: lucid_machines module will load via local workspace path.")


# ---------------------------------------------------------------------------
# Desktop Shortcuts & Launchers
# ---------------------------------------------------------------------------
def create_desktop_shortcut(hw: HardwareProfile, create_shortcuts: bool = True) -> None:
    """Create 1-click Desktop and Start Menu shortcuts on Windows, Linux, or macOS."""
    studio_bat = STUDIO_DIR / "PolysomStudio.bat"
    studio_sh = STUDIO_DIR / "PolysomStudio.sh"
    native_studio_candidates = (
        WORKSPACE_ROOT / "app" / "PolysomStudio.exe",
        WORKSPACE_ROOT / "PolysomStudio.exe",
        WORKSPACE_ROOT / "studio" / "publish" / "app" / "PolysomStudio.exe",
        WORKSPACE_ROOT / "studio" / "publish" / "PolysomStudio.exe",
        WORKSPACE_ROOT / "studio" / "windows" / "publish" / "PolysomStudio.exe",
        WORKSPACE_ROOT
        / "studio"
        / "windows"
        / "PolysomStudio.Windows"
        / "bin"
        / "Release"
        / "net10.0-windows"
        / "PolysomStudio.exe",
        WORKSPACE_ROOT
        / "studio"
        / "windows"
        / "PolysomStudio.Windows"
        / "bin"
        / "Release"
        / "net10.0-windows"
        / "win-x64"
        / "PolysomStudio.exe",
    )
    native_studio_exe = next((path for path in native_studio_candidates if path.is_file()), studio_bat)
    native_setup_candidates = (
        WORKSPACE_ROOT / "app" / "PolysomStudioSetup.exe",
        WORKSPACE_ROOT / "PolysomStudioSetup.exe",
        WORKSPACE_ROOT / "studio" / "publish" / "app" / "PolysomStudioSetup.exe",
        WORKSPACE_ROOT / "studio" / "publish" / "PolysomStudioSetup.exe",
        WORKSPACE_ROOT / "studio" / "windows" / "publish" / "PolysomStudioSetup.exe",
        WORKSPACE_ROOT
        / "studio"
        / "windows"
        / "PolysomStudio.Installer"
        / "bin"
        / "Release"
        / "net10.0-windows"
        / "PolysomStudioSetup.exe",
    )
    native_setup_exe = next((path for path in native_setup_candidates if path.is_file()), None)

    if not create_shortcuts:
        log_info("Skipping shortcut and launcher script writes as requested (--no-shortcuts).")
        return

    # Create studio/PolysomStudio.sh for Linux/macOS with LF line endings
    sh_content = """#!/usr/bin/env bash
cd "$(dirname "$0")/.."
if [ -f "studio/studio_env/bin/python" ]; then
    studio/studio_env/bin/python scripts/launch_studio.py "$@"
elif [ -f ".venv/bin/python" ]; then
    .venv/bin/python scripts/launch_studio.py "$@"
else
    python3 scripts/launch_studio.py "$@"
fi
"""
    studio_sh.write_text(sh_content, encoding="utf-8", newline="\n")
    try:
        studio_sh.chmod(0o755)
    except Exception:
        pass

    log_success("Configured Studio launch scripts in studio/ directory.")

    # Create Windows Desktop & Start Menu .lnk shortcuts via PowerShell
    if hw.is_windows:
        try:
            icon_file = WORKSPACE_ROOT / "studio" / "windows" / "polysom.ico"
            icon_loc = str(icon_file) if icon_file.is_file() else str(native_studio_exe)
            setup_snippet = ""
            if native_setup_exe is not None:
                setup_snippet = f"""
$SetupLnk = Join-Path $StartMenuPath "Polysom Studio Setup.lnk"
if (Test-Path $SetupLnk) {{ Remove-Item $SetupLnk -Force -ErrorAction SilentlyContinue }}
$SetupShortcut = $WshShell.CreateShortcut($SetupLnk)
$SetupShortcut.TargetPath = "{native_setup_exe}"
$SetupShortcut.WorkingDirectory = "{WORKSPACE_ROOT}"
$SetupShortcut.IconLocation = "{icon_loc},0"
$SetupShortcut.Description = "Polysom Studio Setup - Repair or Reconfigure Lucid Machines Engine"
$SetupShortcut.Save()
"""
            ps_script = f"""
$WshShell = New-Object -comObject WScript.Shell
$DesktopDirs = @(
    [Environment]::GetFolderPath('Desktop'),
    [Environment]::GetFolderPath('DesktopDirectory'),
    (Join-Path $env:USERPROFILE 'OneDrive\\Desktop'),
    (Join-Path $env:USERPROFILE 'Desktop')
) | Where-Object {{ $_ -and (Test-Path $_) }} | Select-Object -Unique

foreach ($DesktopPath in $DesktopDirs) {{
    foreach ($Name in @("Polysom Studio.lnk")) {{
        $LnkPath = Join-Path $DesktopPath $Name
        if (Test-Path $LnkPath) {{ Remove-Item $LnkPath -Force -ErrorAction SilentlyContinue }}
    }}
    $Shortcut = $WshShell.CreateShortcut((Join-Path $DesktopPath "Polysom Studio.lnk"))
    $Shortcut.TargetPath = "{native_studio_exe}"
    $Shortcut.WorkingDirectory = "{WORKSPACE_ROOT}"
    $Shortcut.IconLocation = "{icon_loc},0"
    $Shortcut.Description = "Polysom Studio - Lucid Machines AI Engine and Research IDE"
    $Shortcut.Save()
}}

$StartMenuPath = [Environment]::GetFolderPath('Programs')
$StartLnk = Join-Path $StartMenuPath "Polysom Studio.lnk"
if (Test-Path $StartLnk) {{ Remove-Item $StartLnk -Force -ErrorAction SilentlyContinue }}
$StartShortcut = $WshShell.CreateShortcut($StartLnk)
$StartShortcut.TargetPath = "{native_studio_exe}"
$StartShortcut.WorkingDirectory = "{WORKSPACE_ROOT}"
$StartShortcut.IconLocation = "{icon_loc},0"
$StartShortcut.Description = "Polysom Studio - Lucid Machines AI Engine and Research IDE"
$StartShortcut.Save()
{setup_snippet}
"""
            res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, timeout=10.0)
            if res.returncode == 0:
                log_success(f"Created Windows Desktop & Start Menu Shortcuts -> {native_studio_exe.name}")
        except Exception as e:
            log_warning(f"Could not create Windows desktop shortcut: {e}")

    # Create Linux Desktop entry
    if hw.is_linux and not hw.is_wsl:
        try:
            apps_dir = Path.home() / ".local" / "share" / "applications"
            apps_dir.mkdir(parents=True, exist_ok=True)
            desktop_file = apps_dir / "polysom-studio.desktop"
            content = f"""[Desktop Entry]
Type=Application
Name=Polysom Studio
Comment=Lucid Machines AI Engine & Visual Research IDE
Exec={studio_sh}
Path={WORKSPACE_ROOT}
Terminal=false
Categories=Development;Science;ArtificialIntelligence;
"""
            desktop_file.write_text(content, encoding="utf-8", newline="\n")
            desktop_file.chmod(0o755)
            log_success(f"Created Linux application launcher: {desktop_file}")
        except Exception as e:
            log_warning(f"Could not create Linux desktop entry: {e}")


def register_cli_on_path(py_bin: Path, hw: HardwareProfile, enable_path: bool = True) -> None:
    """Register the virtual environment's Scripts/bin directory on User PATH so the Lucid Machines CLI works globally."""
    if not enable_path:
        log_info("Skipping global PATH registration as requested (--no-path).")
        return

    scripts_dir = str(py_bin.parent.resolve())
    scripts_path = Path(scripts_dir)
    cli_names = ("kcx", "polysom", "lucid-machines")
    if hw.is_windows:
        try:
            import winreg

            available_clis = [cli for cli in cli_names if (scripts_path / f"{cli}.exe").exists()]
            cli_label = ", ".join(f"'{c}'" for c in (available_clis or cli_names))
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
                try:
                    current_path, reg_type = winreg.QueryValueEx(key, "Path")
                except FileNotFoundError:
                    current_path, reg_type = "", winreg.REG_EXPAND_SZ
                entries = [p.strip() for p in current_path.split(";") if p.strip()]
                normalized = {os.path.normcase(os.path.normpath(p)) for p in entries}
                target_norm = os.path.normcase(os.path.normpath(scripts_dir))
                if target_norm not in normalized:
                    entries.insert(0, scripts_dir)
                    new_path = ";".join(entries)
                    winreg.SetValueEx(key, "Path", 0, reg_type, new_path)
                    log_success(f"Registered {cli_label} CLIs on Windows User PATH: {scripts_dir}")
                else:
                    log_success(f"Unified {cli_label} CLIs already registered on Windows User PATH: {scripts_dir}")
        except Exception as e:
            log_warning(f"Could not update Windows User PATH: {e}")
    else:
        local_bin = Path.home() / ".local" / "bin"
        try:
            local_bin.mkdir(parents=True, exist_ok=True)
            for cli_name in cli_names:
                cli_bin = py_bin.parent / cli_name
                if cli_bin.exists():
                    target_link = local_bin / cli_name
                    try:
                        if target_link.is_symlink() or target_link.exists():
                            target_link.unlink()
                        target_link.symlink_to(cli_bin)
                        log_success(f"Linked '{cli_name}' CLI to {target_link}")
                    except Exception as e:
                        log_warning(f"Could not symlink '{cli_name}' into ~/.local/bin: {e}")
        except Exception as e:
            log_warning(f"Could not prepare ~/.local/bin for CLI symlinks: {e}")


# ---------------------------------------------------------------------------
# Health Verification
# ---------------------------------------------------------------------------
def verify_installation(py_bin: Path, hw: HardwareProfile, allow_cpu: bool = False) -> bool:
    """Run verification checks on all subsystems."""
    all_ok = True
    print(f"\n{BOLD}Verifying Subsystems:{RESET}")

    # 1. Python Environment Check
    try:
        target_python = subprocess.run(
            [str(py_bin), "-c", "import platform,sys; print(sys.version.split()[0], platform.architecture()[0])"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        runtime_description = target_python.stdout.strip() if target_python.returncode == 0 else "unavailable"
    except (OSError, subprocess.SubprocessError):
        runtime_description = "unavailable"
    log_info(f"Python Runtime: {runtime_description}")

    # 2. PyTorch & GPU
    chk_code = (
        "import torch; "
        "has_cuda = torch.cuda.is_available(); "
        "print('TORCH_OK', torch.__version__, 'CUDA:', has_cuda, torch.cuda.get_device_name(0) if has_cuda else 'CPU')"
    )
    res = subprocess.run([str(py_bin), "-c", chk_code], capture_output=True, text=True)
    if "TORCH_OK" in res.stdout:
        log_success(f"PyTorch Engine: {res.stdout.strip()}")
        if hw.has_nvidia and "CUDA: True" not in res.stdout and not allow_cpu:
            log_error(
                "An NVIDIA GPU was detected, but the native Studio Python environment has no CUDA-enabled PyTorch. "
                "Local inference will run on CPU; repair PyTorch with the matching CUDA wheel before expecting GPU speed."
            )
            all_ok = False
        elif hw.has_nvidia and "CUDA: True" not in res.stdout:
            log_warning("CPU-only PyTorch was explicitly selected; GPU inference is disabled by configuration.")
    else:
        log_error("PyTorch is not present in the native Studio Python environment. Local inference is unavailable.")
        all_ok = False

    # 3. Studio FastAPI & Server
    srv_code = "from lucid_machines.api.server import HAS_FASTAPI, create_app; assert HAS_FASTAPI; print('SERVER_OK')"
    res = subprocess.run([str(py_bin), "-c", srv_code], capture_output=True, text=True)
    if "SERVER_OK" in res.stdout:
        log_success("Studio API & Telemetry Engine: Operational")
    else:
        log_error(f"Studio Server check failed: {res.stderr.strip() or res.stdout.strip()}")
        all_ok = False

    # 4. Frontend Assets
    studio_src = WORKSPACE_ROOT / "studio" / "src"
    if (studio_src / "index.html").exists() and (studio_src / "app.js").exists():
        log_success(f"Studio Frontend Assets: Verified ({len(list(studio_src.glob('*')))} files)")
    else:
        log_error("Studio Frontend Assets missing in studio/src/")
        all_ok = False

    return all_ok


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polysom Studio Comprehensive Automated Installer (Lucid Machines)",
        epilog="Support: contact@lucidmachines.co | https://lucidmachines.co",
    )
    parser.add_argument(
        "--venv", default="studio/studio_env", help="Target virtual environment directory (default: studio/studio_env)"
    )
    parser.add_argument(
        "--cuda",
        default="auto",
        choices=["auto", "13.2", "13.0", "12.8", "12.6", "12.4", "12.1", "11.8", "cpu"],
        help="Target CUDA version",
    )
    parser.add_argument("--skip-torch", action="store_true", help="Skip PyTorch installation")
    parser.add_argument("--no-shortcuts", action="store_true", help="Skip Desktop and Start Menu shortcut creation")
    parser.add_argument("--no-path", action="store_true", help="Skip registering kcx, polysom, and lucid-machines CLIs on User PATH")
    parser.add_argument("--no-launch", action="store_true", help="Do not launch Studio after install")
    parser.add_argument("--verify", action="store_true", help="Only verify existing environment health")
    parser.add_argument("-y", "--yes", action="store_true", help="Automatic yes to all prompts (unattended mode)")
    args = parser.parse_args()

    print_banner()

    TOTAL_STEPS = 5 if args.verify else 6
    hw = HardwareProfile(skip_wsl=bool(args.verify))

    # Step 1: Hardware & System Inspection
    log_step(1, TOTAL_STEPS, "Hardware Stack & Environment Probing")
    log_info(f"Host OS: {hw.os_type} {hw.os_release} ({hw.arch})")
    log_info(f"Target Hardware Engine: {BOLD}{hw.gpu_name}{RESET}")
    if hw.has_nvidia:
        log_info(f"NVIDIA VRAM: {hw.gpu_vram_gb} GB | Driver: {hw.driver_version or 'detected'}")
    if hw.is_wsl:
        log_info("Running inside Windows Subsystem for Linux (WSL2)")
    elif hw.is_windows and hw.wsl_available:
        log_info(f"WSL2 Available: Yes (GPU Acceleration: {hw.wsl_has_gpu})")

    # Resolve python interpreter to use
    venv_path = WORKSPACE_ROOT / args.venv if not Path(args.venv).is_absolute() else Path(args.venv)

    if args.verify:
        is_win = sys.platform == "win32"
        py_name = "python.exe" if is_win else "python"
        bin_dir = "Scripts" if is_win else "bin"
        cand = venv_path / bin_dir / py_name
        if not cand.is_file():
            if args.venv == "studio/studio_env" and os.environ.get("GITHUB_ACTIONS") == "true":
                cand = Path(sys.executable)
            else:
                log_error(f"Virtual environment interpreter not found at: {cand}")
                raise SystemExit(1)
        log_step(2, TOTAL_STEPS, "System Health Verification")
        if not verify_installation(cand, hw, allow_cpu=args.cuda == "cpu"):
            raise SystemExit(1)
        return

    # Step 2: Virtual Environment Setup
    log_step(2, TOTAL_STEPS, "Provisioning Isolated Virtual Environment")
    py_bin, pip_bin = setup_venv(venv_path)

    # Step 3: Hardware Acceleration & PyTorch
    log_step(3, TOTAL_STEPS, "Configuring PyTorch & GPU Acceleration")
    if not args.skip_torch:
        if not install_pytorch(py_bin, hw, cuda_choice=args.cuda):
            log_error("PyTorch setup did not produce a usable runtime; Studio was not launched.")
            raise SystemExit(1)
    else:
        log_info("Skipping PyTorch installation as requested (--skip-torch).")

    # Step 4: Studio Dependencies & Framework
    log_step(4, TOTAL_STEPS, "Installing Studio IDE & Framework Dependencies")
    install_dependencies(py_bin)

    # Step 4b: Automatically compile native C++/AVX2/CUDA ABI library when a local compiler is available
    build_native_script = WORKSPACE_ROOT / "csrc" / "build_native.py"
    if build_native_script.is_file():
        log_info("Attempting automatic native C++/SIMD core build (csrc/build_native.py)...")
        try:
            res_nat = subprocess.run(
                [str(py_bin), str(build_native_script)],
                cwd=str(WORKSPACE_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res_nat.returncode == 0:
                log_info("Built native C++/SIMD core library automatically.")
            else:
                log_info("Native C++ compiler not detected or skipped — Triton/PyTorch fallback active.")
        except Exception:
            log_info("Skipped optional native C++ core build — Triton/PyTorch fallback active.")

    # Step 5: Desktop Shortcuts & Launchers
    log_step(5, TOTAL_STEPS, "Configuring Launchers, Shortcuts & Global CLI PATH")
    create_desktop_shortcut(hw, create_shortcuts=not args.no_shortcuts)
    register_cli_on_path(py_bin, hw, enable_path=not args.no_path)

    # Step 6: Diagnostic Verification
    log_step(6, TOTAL_STEPS, "End-to-End Installation Verification")
    healthy = verify_installation(py_bin, hw, allow_cpu=args.cuda == "cpu")

    print("\n" + "=" * 80)
    if healthy:
        print(f"{GREEN}{BOLD}   POLYSOM STUDIO INSTALLATION COMPLETED SUCCESSFULLY!{RESET}")
        print("   Ready for local Triune MoE model research, training, and dynamic routing.")
    else:
        print(f"{YELLOW}{BOLD}   INSTALLATION FINISHED WITH WARNINGS{RESET}")
        print("   Studio was not launched because one or more required components failed verification.")
    print("=" * 80 + "\n")

    if not healthy:
        raise SystemExit(1)

    cpu_marker = venv_path / ".cpu-only"
    if args.cuda == "cpu":
        cpu_marker.touch()
    elif not args.skip_torch:
        cpu_marker.unlink(missing_ok=True)

    print("Launch commands:")
    print(f"  • Windows: Double-click {BOLD}PolysomStudio.exe{RESET} or desktop icon 'Polysom Studio'")
    print(f"  • Linux/macOS: Run {BOLD}studio/PolysomStudio.sh{RESET}")
    print(f"  • CLI / Custom Port: {BOLD}python scripts/launch_studio.py --port 8000{RESET}\n")

    # Prompt to launch
    should_launch = not args.no_launch
    if not args.yes and not args.no_launch:
        try:
            choice = input(f"{BOLD}Would you like to launch Polysom Studio now? [Y/n]: {RESET}").strip().lower()
            should_launch = choice in ("", "y", "yes")
        except (KeyboardInterrupt, EOFError):
            should_launch = False

    if should_launch:
        print(f"\n{CYAN}Starting Polysom Studio...{RESET}\n")
        launch_script = WORKSPACE_ROOT / "scripts" / "launch_studio.py"
        subprocess.Popen([str(py_bin), str(launch_script)])


if __name__ == "__main__":
    main()
