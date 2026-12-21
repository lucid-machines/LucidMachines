## v1.1.1 — KCX/Studio Sync, Vectorized NVFP4 GEMV v2, and Refreshed Research Papers

**Released December 21, 2026.** Current stable release of Lucid Machines (`lucid-machines` / `kcx` / Polysom Studio). It includes the Triune architecture, CentroidSteer optimizer, Junkie model configurations, standalone KCX CLI (with full core engine dependencies), Polysom Studio desktop app, and refreshed Paper 1 & Paper 2 PDFs. It does **not** include trained Junkie weights or a hosted inference service.

### Highlights in `v1.1.1`
- **Vectorized NVFP4 GEMV v2 + Default QKV / Gate+Up / `lm_head` Packing:** `2.25x–3.92x` faster per-projection Triton NVFP4 GEMV (`+39.2%` warm decode speedup on `Qwen3-4B`, reaching `57.62 tok/s` median / `59.13 tok/s` peak, `56.48 tok/s` end-to-end = `+65.8%` vs. Unsloth `34.07 tok/s` in `3.44 GB` VRAM on RTX 5070 Laptop 8 GB).
- **Native Ollama / GGUF Loading Without Ollama Daemon:** `kcx launch ollama:<tag> --ggml/--nvfp4` and Polysom Studio load local Ollama GGUF blobs directly off disk via Polysom's Triton GGML (`Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) or NVFP4 kernels.
- **Full KCX ↔ Framework ↔ Polysom Studio Sync:** Standalone `lucid_machines-1.1.1-py3-none-any.whl` ships all core engine dependencies; interactive `kcx` auto-detects and streams through a live Polysom Studio engine (`:8000`); unified `kcx update --apply` and Studio in-app updates support both SHA-256-verified wheels and clean Git checkouts (`git pull --ff-only` + native kernel rebuild).
- **Workflow & API Parity:** OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages` with `cache_read_input_tokens`) endpoints, `kcx connection`, `kcx status`, `kcx monitor`, `kcx logs`, `enable_thinking` toggle, and WebView2-safe Portal modals with zero-cache Studio static assets.
- **Refreshed Papers 1 & 2:** Added 5-seed FP32-master LR-swept 7-optimizer benchmark (`CentroidSteer` #1 of 7, beating `Muon + AdamW` by `-0.0307` nats at `-45.6%` total memory), `Qwen3-4B` cold/warm serving table, and controlled 5M-token equal-FLOPs architecture ablation (`Junkie Looped` `1.7260` BPB vs. `1.7399` GLA / `1.9114` Dense SDPA).

### Choose a download (`v1.1.1`)

| Platform | File | Getting started |
| --- | --- | --- |
| Windows x64 (Installer) | [PolysomStudioSetup.exe](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/PolysomStudioSetup.exe) | Unsigned installer (SmartScreen warning expected until SignPath signing in `v1.2.0`). Provisions runtime, native C/AVX2 DLL, and Polysom Studio + KCX. |
| Windows x64 (Portable) | [PolysomStudio-1.1.1-win-x64.zip](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/PolysomStudio-1.1.1-win-x64.zip) | Extract the full archive to a writable folder and launch `PolysomStudio.exe`. |
| Linux x86-64 | [PolysomStudio-1.1.1-linux-x86_64.tar.gz](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/PolysomStudio-1.1.1-linux-x86_64.tar.gz) | Portable AppDir bundle. |
| macOS arm64 | [PolysomStudio-1.1.1-macos-arm64.tar.gz](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/PolysomStudio-1.1.1-macos-arm64.tar.gz) | Unsigned Apple Silicon bundle. |
| Python 3.10+ (Standalone KCX) | [lucid_machines-1.1.1-py3-none-any.whl](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/lucid_machines-1.1.1-py3-none-any.whl) | Install a [PyTorch build for your hardware](https://pytorch.org/get-started/locally/), then `pip install ./lucid_machines-1.1.1-py3-none-any.whl`. |
| Python Source | [lucid_machines-1.1.1.tar.gz](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/lucid_machines-1.1.1.tar.gz) | Full source distribution. |

**Verify downloads:** Compare SHA-256 digests against [SHA256SUMS.txt](https://github.com/lucid-machines/LucidMachines/releases/download/v1.1.1/SHA256SUMS.txt).

[Website](https://lucidmachines.co) · [Live Roadmap](https://github.com/lucid-machines/LucidMachines/blob/main/docs/ROADMAP.md) · [Report an issue](https://github.com/lucid-machines/LucidMachines/issues)

---

## v1.0.0 — Inaugural Release (Archived)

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
