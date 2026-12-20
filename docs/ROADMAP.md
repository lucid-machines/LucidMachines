# Lucid Machines - Roadmap

_Last updated: 2026-12-20 (current release `v1.1.1`, next release `v1.2.0`)_

This file is the live status board: what is shipping, what is running right now, what research is being prepared for publication, and the concrete goals for the next release. For the long-horizon architecture ideas (MLA, radix prompt cache, loss-free routing, etc.) see [FRONTIER_RESEARCH_ROADMAP.md](FRONTIER_RESEARCH_ROADMAP.md). For manuscript status see [papers/README.md](../papers/README.md) and [papers/PUBLICATION_CHECKLIST.md](../papers/PUBLICATION_CHECKLIST.md).

---

## 1. Now: Junkie v5 "usable frontier" campaign (Active)

Single-checkpoint Junkie v5 campaign (`scripts/chain_v5_usable_frontier.sh`) run end-to-end on one RTX 5070 Laptop GPU (8 GB; ~6,998 MiB usable in WSL), from dense CPT through MoE co-adaptation, chat SFT, RLVR, two-track evaluation, HF export, and a leaderboard kit.

| Stage | What | Status | Result |
| --- | --- | --- | --- |
| 18a1 | Dense CPT (3,000 steps) | Done | val `3.7463 -> 3.4140`, best train `2.7758` (`checkpoints/junkie_v5_usable_cpt/`) |
| 18a2 | MoE NVFP4 co-adaptation (300 steps) | Done | val `3.4289`; 640 experts packed (`2,015.2M` params) |
| 18b | Chat SFT (800 steps) | Done | `chat_val 2.9135 -> 1.7526`, best at final step (`junkie_v4_chat_best.pt`, `chat_sft_metrics.json`) |
| 18c | RLVR self-play curriculum (100 steps) | Partial | reached step 75; rewards flat `~0.15-0.20`; `junkie_v4_rlvr_latest.pt` exists |
| 18d | Two-track MC eval + GSM8K TIR + HF export + leaderboard kit | **Blocked / not running** | track 1 at 11/14 task-lines; see below |

**18d results captured so far (n=150, cross-entropy / MC, no NVMe RAG):**

- `loops_2`: arc_easy `0.3200`, arc_challenge `0.2733`, piqa `0.5600`, hellaswag `0.3000`, boolq `0.6200`, winogrande `0.4933`, mmlu `0.1800`.
- `adaptive_calm`: arc_easy `0.3000`, arc_challenge `0.2667`, piqa `0.5667` (slightly worse than `loops_2`, no measured win yet).
- Missing: remaining track 1 tasks, `adaptive_calm` on the rest, track 2, GSM8K TIR, `benchmarks/junkie_v5_usable_track1_mc.json`, `..._track2_mc.json`, `..._gsm8k_tir.json`, `release/hf_junkie_v5_usable`.

**18d blocker and fix plan:**

- The stage died silently (`state: running` left stale in `v5_usable_status.json` since 2026-12-14; no traceback, no `FAILED` line, no artifact) at least 4 times, correlated with host/Modern Standby suspends and WSL restarts.
- Previous runs had no recovery file. Stage 18d now uses `eval_downstream.py --resume` to save each completed mode/task pair in `<report>.json.partial`. Restart with the same inputs and arguments; the unfinished task restarts. The final report appears only after all tasks finish.
- Next actions: relaunch 18d under supervision on a host that stays awake; capture the cause of any further termination (OOM, standby, or external WSL shutdown).

**18c decision:** RLVR was allowed to finish rather than cut short because 18d falls back `RLVR_BEST -> RLVR_FINAL -> SFT_PICK`; a half-trained truncated checkpoint would otherwise become the eval target. If RLVR is abandoned in a future run, export/eval must pin `SFT_PICK` explicitly.

---

## 2. Shipped: v1.1.1, v1.1.0 and earlier

- **Core architecture and kernels (`v1.0.0`, Nov 2026):** Triune 3-tier architecture (`TriuneTransformer`, `VectorisedGLA`, `MoE_FFN`, 3-exit CALM), native C/AVX2/CUDA/Triton operator engine, `LayerStreamingEngine`, 3-tier `CentroidSteerOptimizer` (Muon + CentroidSteer + AdamW), NVFP4/FP8 quantization, self-speculative decoding, `compress_mode`, Polysom Studio desktop app + WPF/Inno installer, KCX CLI.
- **Junkie scale-up so far:** `494.08M` looped MoE pretrain (10,000 steps) upcycled to `2.35B` (`293.5M` dense core + `2,015.2M` across 640 NVFP4 experts) resident in ~6.9 GB.
- **v1.1.0 (Dec 2026):** Hub search/cache/activate across Polysom Studio, KCX, and Python (`engine_client.Hub`, `/v1/datasets/*`), shared Hub cache + selection, Studio conversation search and command palette, agent approval checkpoints, pointer-copy supervision preservation and best-checkpoint healing, resumable optimizer sweeps, offline eval isolation, native-engine ARM guard (`engine.cpp`), CI green on Python 3.10-3.13 + Windows packaging + website + papers.
- **v1.1.1 (Dec 2026):** Hotfix release adding the Anthropic Messages API (`POST /v1/messages`), one-command `kcx launch`/`connect`/`pull`, direct GGUF loading, strict adapter export/merge validation, native Triton GGML Q4_K/Q8_0/Q4_0 GEMV and NVFP4 backward kernels, three-tier MoE expert pager, HF fast-kernel patching, packed SFT, Studio neutral defaults with opt-in workspace/tools/skills, measured agent telemetry, `enable_thinking` forwarding, and HF prefill `logits_to_keep`; completed kernel/paging wiring and KCX disk-preload parity. Windows unsigned; no trained Junkie weights.
- **Release engineering:** release workflow builds Python wheel/sdist, Windows installer/ZIP, Linux AppDir, macOS app bundle, papers PDFs, per-file `.sha256` sidecars, and `SHA256SUMS.txt`, then stages a draft GitHub release. `v1.1.0` was published on 2026-12-17 and `v1.1.1` on 2026-12-20, each with 17 assets (8 artifacts, 8 `.sha256` sidecars, and `SHA256SUMS.txt`; Windows unsigned; no trained Junkie weights). PyPI publishing (OIDC Trusted Publishing), winget manifest generation/submission, and the website manifest are wired and gated where noted.

---

## 3. Distribution & release trust (`v1.2.0`)

**Policy for v1.1.1:** ship unsigned. Release notes must state that the Windows installer is unsigned until v1.2.0 and show how to verify `SHA256SUMS.txt`.

**v1.2.0 goals - remove SmartScreen / "Unknown publisher" friction without paying:**

- [ ] **Apply to SignPath Foundation now** (free for OSI-licensed OSS, no personal ID, ~1-2 week approval queue; manual approval per release). Repo qualifies: public, Apache-2.0, CI-built.
- [ ] **SignPath workflow wiring** in `release.yml` before checksums/draft release: sign `PolysomStudio.exe`, `PolysomStudioSetup.exe`, and the Inno Setup output; gated on secrets so it stays inert until approved.
- [ ] **Microsoft Store MSIX**: free individual developer registration (fee removed in 2026), package `studio/publish/app` as MSIX with `runFullTrust`, gate/disable the in-app self-updater for the Store build, submit. Store signs the package and delivers it - zero warning from day one.
- [~] **PyPI trusted publishing** wired in `release.yml` (`publish-pypi` job, environment `pypi`); pending one-time PyPI Trusted Publisher setup for `lucid-machines`.
- [~] **winget manifest generation + gated PR submission** wired (`scripts/generate_winget_manifest.py`, `release-winget` artifact, `submit-winget` job); pending `WINGET_TOKEN` secret and first `microsoft/winget-pkgs` PR.
- [ ] **GitHub build provenance attestations** (`actions/attest-build-provenance`) so unsigned artifacts can be verified with `gh attestation verify`.
- [ ] **macOS/Linux**: no paid Apple signing; document Gatekeeper workaround for the `.app` tar.gz and steer users to wheel/Python; keep Linux AppDir tar.gz.

---

## 4. Research programme & planned publications

Preprints live in `papers/` (CC BY 4.0), software in the repo (Apache-2.0). Plan is **arXiv preprints first**, then peer-reviewed venues. Manuscript metadata and pre-flight gates are in [papers/PUBLICATION_CHECKLIST.md](../papers/PUBLICATION_CHECKLIST.md).

| # | Working title | Status | Evidence needed | Target |
| :-: | --- | --- | --- | --- |
| 1 | **CentroidSteer: Activation-Guided Low-Rank Subspace Optimization on the Stiefel Manifold for Sparse Mixture-of-Experts** | Manuscript + figures + bibliography ready; 5-seed suites validated | Finish interrupted `checkpoints/paper_evidence_run` (step 3a fp32 sweep), stage arXiv tarball, submit | arXiv (first), then optimization/ML venue |
| 2 | **Triune: A Memory-Virtualizing and Constant-State Transformer Architecture for Long-Context Autoregressive Models** | Manuscript ready; refresh numbers for v1.1 systems (Hub, native engine) before submission | Re-run strict build + sync website; submit after Paper 1 | arXiv (second), then systems/ML venue |
| 3 | **Junkie: Looped Split-Plasticity MoE, NVFP4 Co-Adaptation, and Memory Cartridges on an 8 GB Consumer GPU** (working title) | Not started; evidence being generated now | Complete 18c/18d (two-track eval, GSM8K TIR, HF export), dense-vs-junkie ablation, multi-billion-token scaling + matched dense baseline, memory-pack/compression results, held-out BPB | arXiv after Paper 1-2; workshop/conference |
| 4 | **Conformal CALM + JEV early exits: calibration curves, coverage/FLOPs, and speculative decoding** (working title, may merge with Paper 2 or stand alone) | Data exists (85k eval tokens, AUROC 0.8159 Reflex / 0.8319 Limbic, coverage curve; JEV adapters/objective present) | Held-out JEV vs logit-agreement comparison, coverage matching fairness, latency accounting, seed variance | arXiv / workshop |
| 5 | **Memory-virtualized training of 2.35B NVFP4 MoE in 8 GB** (candidate systems paper, may fold into Paper 3) | Implementation + partial traces exist | Clean VRAM/throughput table under fixed batch/token budgets; ablation of streaming + checkpointing + NVFP4 | only if Paper 3 needs separation |

**Publication baseline rules (all papers):**

- Every headline number must have a committed JSON artifact and a script that regenerates it; reused baselines must be cited with exact versions.
- Separate trained checkpoints from config-only (`meta`) numbers; report PPL/BPB and accuracy at stated token budgets, never mix scales.
- Release code + checkpoints/evals under Apache-2.0 (weights per their release note) and sync website paper metadata on submission.

---

## 5. Goals by horizon

### Now (v1.1.x)
- [x] CI green on Python 3.10-3.13, Windows packaging, website, papers for `v1.1.0`.
- [x] Publish `v1.1.0` [GitHub release](https://github.com/lucid-machines/LucidMachines/releases/tag/v1.1.0) with checksums; update website release manifest.
- [x] CI green on Python 3.10-3.13, Windows packaging, website, papers for `v1.1.1`.
- [x] Publish `v1.1.1` [GitHub release](https://github.com/lucid-machines/LucidMachines/releases/tag/v1.1.1) with checksums; update website release manifest.
- [x] Add per-task checkpointing/resume to `scripts/eval_downstream.py`.
- [ ] Relaunch 18d under a supervisor.
- [ ] Complete 18d: track 1 + track 2 MC evals, GSM8K TIR, `release/hf_junkie_v5_usable`, leaderboard kit, and per-task deltas (`adaptive_calm` vs `loops_2`).
- [x] Add "Download verification (this release is unsigned)" section to `docs/releases/v1.1.0.md` and README/website docs.
- [ ] Submit SignPath Foundation application.

### v1.2.0 (distribution + visibility)
- [ ] SignPath-signed Windows artifacts in the release workflow.
- [ ] Microsoft Store MSIX listing (free individual account) as primary consumer download.
- [ ] winget manifest + PyPI publication; GitHub provenance attestations.
- [ ] arXiv submission of Paper 1, then Paper 2 (pending evidence run completion and advisor/co-author review).

### Next research cycle (post-v5)
- [ ] Scale Junkie v5 usable beyond the current ~150-200M tokens: multi-billion-token run, matched dense baseline, held-out BPB + full `lm-eval-harness` splits; fixed-seed ablations of RLVR and adaptive-CALM decode.
- [ ] Decide whether 18c RLVR is continued or replaced by a better-rewarded curriculum before scaling.
- [ ] Draft Paper 3 (Junkie) from completed v5 artifacts; draft Paper 4 (CALM/JEV) if the comparison is strong enough.
- [ ] Complete `checkpoints/paper_evidence_run` and re-stage arXiv packages.

### Long horizon (frontier roadmap)
- [ ] Multi-GPU FSDP2/torchrun for `triune-2.5b` / `triune-7b`; move beyond single 8 GB GPU.
- [ ] Implement remaining items in [FRONTIER_RESEARCH_ROADMAP.md](FRONTIER_RESEARCH_ROADMAP.md): MLA in Cortex, radix/constant-state prompt cache, auxiliary-loss-free routing, full JEV predictive objective.
- [ ] GGUF export and external runtime parity for Junkie.
