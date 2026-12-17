## v1.0.0 — Triune, KCX and Polysom Studio

**Released November 24, 2026.** This is the first public build of Lucid Machines. It includes the Triune model framework, CentroidSteer optimizer, Junkie model configurations, KCX command line and Polysom Studio. It does **not** include trained Junkie weights or a hosted inference service.

### Choose a download

| Platform | File | Getting started |
| --- | --- | --- |
| Windows x64 | [Polysom Studio portable ZIP](https://github.com/lucid-machines/LucidMachines/releases/download/v1.0.0/PolysomStudio-1.0.0-win-x64.zip) | Extract the **entire** archive to a writable folder. Run `PolysomStudioSetup.exe` from that folder to provision the runtime, then open `PolysomStudio.exe`. |
| Python 3.10+ | [KCX and Python framework wheel](https://github.com/lucid-machines/LucidMachines/releases/download/v1.0.0/lucid_machines-1.0.0-py3-none-any.whl) | Use a fresh environment. Install a [PyTorch build for your hardware](https://pytorch.org/get-started/locally/) first, then run the commands below. |
| Python source | [Source distribution](https://github.com/lucid-machines/LucidMachines/releases/download/v1.0.0/lucid_machines-1.0.0.tar.gz) | For rebuilding the Python package. For the full repository, use the [tagged source tree](https://github.com/lucid-machines/LucidMachines/tree/v1.0.0). |

```sh
python -m pip install ./lucid_machines-1.0.0-py3-none-any.whl
kcx --version
kcx doctor
```

**Verify downloads:** Compare the file's SHA-256 with [SHA256SUMS.txt](https://github.com/lucid-machines/LucidMachines/releases/download/v1.0.0/SHA256SUMS.txt). Use `Get-FileHash <file> -Algorithm SHA256` in PowerShell or `sha256sum <file>` on Linux.

### What's changed on main since this release?

These changes are **not in the v1.0.0 downloads**. [Compare the release with main](https://github.com/lucid-machines/LucidMachines/compare/v1.0.0...main) for the current development history.

- **KCX and Polysom:** Interactive terminal launcher, project switching, session search and resume, an engine command bridge, and a Studio command palette.
- **Junkie research:** Recurrent depth, split logic and plastic experts, adaptive halting, pointer copying, retrieval and reusable memory cartridges. These are experimental capabilities, not quality claims.
- **Training and inference:** Dense-core laptop training, NVFP4 expert paths on supported hardware, cache fixes, preservation of the best validation checkpoint and copy-head supervision during selective training.
- **Evaluation:** Multi-seed optimizer sweeps, resumable trials and expert-use measurements from actual routing decisions on real text.

### Upgrading from this build

v1.0.0 has no built-in updater. For the first upgrade, close Studio, back up your workspace and keep the old folder until you have verified the new installation. Do not overwrite checkpoints or copy an old virtual environment into a new install.

[Website](https://lucidmachines.co) · [Current documentation](https://github.com/lucid-machines/LucidMachines#readme) · [Report an issue](https://github.com/lucid-machines/LucidMachines/issues) · [Original technical notes](https://github.com/lucid-machines/LucidMachines/blob/v1.0.0/RELEASE_NOTES.md)
