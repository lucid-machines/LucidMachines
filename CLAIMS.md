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

## 2. Optimizer Validation (`Aksa` — Paper 1, `github.com/lucid-machines/aksa`)

| Claim | Measured Result | Artifact | Script | Commit | Status |
|---|---|---|---|---|---|
| 8-optimizer, 3-seed LR-swept Mixtral-199.5M MoE (`85.3%` experts, A100-40GB, single archived shard, `wd=0.01`) | **Aksa + Muon/8-bit**: **`3.8387 ± 0.0064`** (PPL `46.47`, `0.627 B/p` tot); **Pure Aksa**: **`3.9781 ± 0.0057`** (PPL `53.42`, `0.345 B/p` exp, `18.7k tok/s`) beats FP32 AdamW (`4.0411`, `>11σ`), Muon+8-bit (`3.9958`), Fira (`4.0337`), GaLore (`4.2091`), and Aksa-Random (`4.0377`, `>10σ`) | [`benchmarks/paper1_aksa_wd001_verify_3seed.json`](benchmarks/paper1_aksa_wd001_verify_3seed.json), [`benchmarks/paper1_baselines_same_shard_3seed.json`](benchmarks/paper1_baselines_same_shard_3seed.json) | [`scripts/benchmark_optimizer_lr_sweep.py`](scripts/benchmark_optimizer_lr_sweep.py) | `c4a266c` | **Verified** |
| Active-FLOP-matched 71.8M Dense Llama 3-seed Control (`wd=0.01`, RTX 5070) | **Pure Aksa**: **`4.5822 ± 0.0153`** (`0.340 B/p` FFN) beats APOLLO (`4.6141`), Aksa-Random (`4.6239`), and FP32 AdamW (`4.6629`, `>5σ`); activation-guided gain over random is `43%` larger on Sparse MoE | [`benchmarks/paper1_dense_llama_control_3seed.json`](benchmarks/paper1_dense_llama_control_3seed.json) | [`scripts/benchmark_optimizer_lr_sweep.py`](scripts/benchmark_optimizer_lr_sweep.py) | `16189c6` | **Verified** |
| Single-epoch 300M-token Chinchilla pretraining (199.5M Mixtral MoE, `bs=32` compiled, A100-80GB, `wd=0.01`) | **Pure Aksa**: **`3.7138`** (PPL `41.01`, `55.8k tok/s`, `1.281 B/p` tot) strictly Pareto-dominates APOLLO (`3.7359`, PPL `41.93`, `53.0k tok/s`, `1.496 B/p`) across quality, memory, and speed; within `0.023` nats of FP32 AdamW (`3.6907`) at `23.2×` smaller expert state | [`benchmarks/paper1_chinchilla_300m.json`](benchmarks/paper1_chinchilla_300m.json) | [`scripts/benchmark_aksa_chinchilla.py`](scripts/benchmark_aksa_chinchilla.py) | `a9c71a8` | **Verified** |
| Stock HF `allenai/OLMoE-1B-7B-0924` (6.92B total, 64 experts = `93.1%`, 1× 40GB A100, BF16 + grad ckpt) | FP32 AdamW & 8-bit AdamW **OOM** (`>40 GB`); 1-line **Aksa** (`use_8bit_base=True` for `6.9%` non-expert tier) fits at **`27.85 GB`** peak VRAM, **`421 MB` (`0.0685 B/p` = `0.55 bits/p`)** unquantized expert state (`2.05×` smaller than APOLLO `864 MB`), running **`518 tok/s`** (`+19.8%` vs APOLLO `432`, `+28.7%` vs LoRA `402`) | [`benchmarks/paper1_olmoe_7b.json`](benchmarks/paper1_olmoe_7b.json) | [`scripts/benchmark_aksa_olmoe_7b.py`](scripts/benchmark_aksa_olmoe_7b.py) | `9ff06a6` | **Verified** |
| Rank & zero-byte residual tail sensitivity (`wd=0.01`, RTX 5070) | Stable within `0.02` nats across `r ∈ [8, 64]`; zero-byte residual tail (`λ_tail = 0.5`) yields **`-0.518` nats** (`5.886 → 5.368`) at `0.00 B/p` extra state | [`benchmarks/aksa_sensitivity.json`](benchmarks/aksa_sensitivity.json) | [`scripts/benchmark_aksa_sensitivity.py`](scripts/benchmark_aksa_sensitivity.py) | `f5d45ca` | **Verified** |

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
