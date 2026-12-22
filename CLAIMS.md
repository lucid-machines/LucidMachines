# Lucid Machines — Public Claims Ledger (`CLAIMS.md`)

Every quantitative claim made across the repository, website (`lucidmachines.co`), release notes, and technical papers maps directly to an executable script, a checked-in JSON artifact, and a git commit. Negative and incomplete findings are listed alongside positive results.

Status legend:
- **Verified**: Reproduced on local hardware with checked-in JSON artifact and passing parity/correctness checks.
- **Preliminary**: Measured on small-scale or partial runs; larger-scale or external-harness confirmation still pending.
- **Negative / Open**: Measured result did not validate the hypothesis or requires architectural change before claiming.

---

## 1. Inference Engine & Custom Kernels (RTX 5070 Laptop GPU, 8 GB SM120)

| Claim | Measured Result | Artifact | Script | Commit | Status |
|---|---|---|---|---|---|
| `Qwen3-4B` NVFP4 + `Qwen3-0.6B` NVFP4 dual-CUDA-Graph speculative decoding | **102.59 tok/s** decode (`100.22` E2E) on math, **96.94 tok/s** code, **80.76 tok/s** reasoning; **93.43 tok/s** mean (`1.26×` over NVFP4 baseline, `2.72×–2.99×` over Unsloth `34.34 tok/s`), `4.37 GB` peak VRAM, `49.0%` mean acceptance, exact greedy parity (`prefix80_match=True`) | [`benchmarks/qwen3_4b_speculative_benchmark.json`](benchmarks/qwen3_4b_speculative_benchmark.json) | [`scripts/benchmark_qwen3_speculative.py`](scripts/benchmark_qwen3_speculative.py) | `2d9cdc1` | **Verified** |
| `Qwen3-4B` NVFP4 single-model decode (vectorized GEMV v2 + small-M Tensor-Core + QKV/Gate+Up/`lm_head` packing) | **72.94–74.56 tok/s** decode (`73.96 tok/s` mean) on RTX 5070 in `3.36 GB` VRAM (`2.15×` faster than Unsloth `34.34 tok/s`; warm sustained median `57.62 tok/s`, peak `59.13 tok/s` in earlier run) | [`benchmarks/qwen3_4b_speculative_benchmark.json`](benchmarks/qwen3_4b_speculative_benchmark.json), [`benchmarks/qwen3_4b_rtx5070_benchmark.json`](benchmarks/qwen3_4b_rtx5070_benchmark.json) | [`scripts/benchmark_qwen3_4b.py`](scripts/benchmark_qwen3_4b.py) | `78b55ef`, `2d9cdc1` | **Verified** |
| Small-M NVFP4 Tensor-Core kernel (`m <= 16`) | `2.3×` faster `Gate+Up` (`0.295 → 0.127 ms`), `1.7×` faster `Down` & `lm_head`, `0.00000` relative error vs PyTorch reference | [`lucid_machines/kernels/fast_nvfp4.py`](lucid_machines/kernels/fast_nvfp4.py) | inline microbench + `scripts/benchmark_qwen3_speculative.py` | `2d9cdc1` | **Verified** |
| Native Triton GGML GEMV (`Q4_K`, `Q8_0`, `Q4_0`, `Q3_K`, `IQ4_XS`) | `4096×4096`, `M=1`: `Q4_K` `0.0435 ms` (`9.00 MB`), `Q8_0` `0.0536 ms` (`17.00 MB`), `Q3_K` `0.052 ms`, `IQ4_XS` `0.138 ms` vs BF16 `0.1328 ms` (`32.00 MB`); bit-for-bit / `<0.005` rel err | [`lucid_machines/kernels/fast_ggml.py`](lucid_machines/kernels/fast_ggml.py) | [`tests/test_ggml_kernels.py`](tests/test_ggml_kernels.py) | `ee67575` | **Verified** |
| Fused Triton NVFP4 backward `dX = dY @ W_deq` | `M=256, 4096×4096`: `0.4566 ms` with `+0.00 MB` transient weight buffer vs `0.4150 ms` (`+32.00 MB` BF16 materialization) | [`lucid_machines/kernels/fast_nvfp4.py`](lucid_machines/kernels/fast_nvfp4.py) | [`tests/test_nvfp4_fused_backward.py`](tests/test_nvfp4_fused_backward.py) | `1796912` | **Verified** |
| Fair QLoRA fine-tuning comparison vs Unsloth (`Qwen3-4B`, same GPU & dataset) | Same-hardware throughput and VRAM parity/advantage logged in artifact | [`benchmarks/genuine_unsloth_vs_triune_results.json`](benchmarks/genuine_unsloth_vs_triune_results.json) | [`scripts/benchmark_genuine_unsloth_vs_triune.py`](scripts/benchmark_genuine_unsloth_vs_triune.py) | `78b55ef` | **Verified** |

---

## 2. Optimizer Validation (`CentroidSteer` — Paper 1)

| Claim | Measured Result | Artifact | Script | Commit | Status |
|---|---|---|---|---|---|
| 5-seed LR-swept 7-optimizer FineWeb-Edu validation (FP32 master weights) | CentroidSteer + Muon achieves lowest mean validation loss across 5 seeds (~`0.002` nats margin over tuned AdamW/Muon baselines; validated, not a universal proof) | [`benchmarks/optimizer_lr_sweep_fp32_master.json`](benchmarks/optimizer_lr_sweep_fp32_master.json) | [`scripts/benchmark_optimizer_suite.py`](scripts/benchmark_optimizer_suite.py) | `abfa5b4` | **Verified** |
| Triangular QR residual & amortization overhead | Subspace projection amortized cleanly across steps | [`benchmarks/triangular_qr_residual_results.json`](benchmarks/triangular_qr_residual_results.json), [`benchmarks/centroidsteer_amortization_results.json`](benchmarks/centroidsteer_amortization_results.json) | [`scripts/benchmark_optimizer_suite.py`](scripts/benchmark_optimizer_suite.py) | `abfa5b4` | **Verified** |

---

## 3. Junkie Architecture & Training Campaigns (Paper 2)

| Claim | Measured Result | Artifact | Script | Commit | Status |
|---|---|---|---|---|---|
| 5M-token equal-FLOPs controlled ablation (`Junkie Looped` 8-expert `105M` active / `163M` total vs `Plain-GLA` & `Dense SDPA`) | `Junkie Looped` **1.7260 BPB** vs `Plain-GLA` **1.7399 BPB** vs `Dense SDPA` **1.9114 BPB** at matched FLOPs | [`benchmarks/dense_vs_junkie_ablation_5m.json`](benchmarks/dense_vs_junkie_ablation_5m.json) | [`scripts/benchmark_dense_vs_junkie.py`](scripts/benchmark_dense_vs_junkie.py) | `abfa5b4` | **Preliminary** (5M tokens; 50M–100M scaling pending) |
| Conformal CALM + JEV dynamic exit calibration (`Junkie v2`) | Calibrated exit thresholds and token-level routing telemetry | [`benchmarks/calm_calibration.json`](benchmarks/calm_calibration.json), [`benchmarks/dynamic_exits_results.json`](benchmarks/dynamic_exits_results.json) | [`scripts/benchmark_dynamic_exits.py`](scripts/benchmark_dynamic_exits.py) | `abfa5b4` | **Verified** |
| **Junkie v5 2.35B (640 experts) zeroed-expert contribution audit** | `healed_best.pt` (CPT): full `4.7747` vs zeroed experts `4.7359` (`+0.0388` nats, **46.72% dead experts**, `341/640` active). `junkie_v4_best.pt` (RLVR): full `4.8248` vs zeroed `4.8183` (`+0.0065` nats, **43.28% dead experts**, `363/640` active). 40-step WDDM QLoRA revival regressed (`4.8912`, `48.12%` dead). | [`benchmarks/junkie_v5_expert_contribution_audit.json`](benchmarks/junkie_v5_expert_contribution_audit.json) | [`scripts/audit_expert_contribution.py`](scripts/audit_expert_contribution.py) | `ee67575` | **Negative / Open** — 64 experts/layer is over-sliced for a single-laptop token budget; future Junkie scaling focuses on the 8-expert `Junkie Looped` architecture |

---

## 4. Explicit Non-Claims & Pending Verification

- **No trained Junkie weights are included in `v1.1.1`**: `v1.1.1` ships open-source architecture, kernels, training code, KCX CLI, and Polysom Studio.
- **SFT loss (`1.7526`) is NOT comparable to CPT pretraining loss (`3.4140`)**: Assistant-masked chat SFT operates on a different data distribution and loss mask and is never presented as a pretraining progression.
- **Official `lm-eval-harness` cross-check**: Pending before claiming external downstream benchmark comparability.
- **Windows installer signing**: `PolysomStudioSetup.exe` is currently unsigned (SHA-256 checksums are published in `SHA256SUMS.txt` and `website/release-manifest.json`; SignPath/Trusted Signing is planned for `v1.2.0`).
