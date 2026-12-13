---
description: Mandatory directive to utilize the full Lucid Machines kernel, precision (NVFP4/MXFP8/FP8/BF16), runtime streaming, optimizer, and data stack to maximize hardware efficiency across every model, trainer, API, and CLI path.
trigger: always_on
---

# Mandatory Full Framework Technology & Hardware Utilization

Before writing any new training loop, inference path, kernel call, precision wrapper, optimizer setup, or dataloader, **audit and activate every applicable technology already built in the Lucid Machines framework** rather than defaulting to naive PyTorch fallbacks or unoptimized defaults.

## 1. Custom Kernels (`lucid_machines/kernels/` & `lucid_machines/ops/`)
- Always enable Triton/native acceleration when CUDA is present (`set_turbo_mode(True)` from `lucid_machines.kernels.dispatcher`).
- Never materialize full `[B, S, V]` FP32 logit tensors during training when targets are known: use `chunked_cross_entropy_from_hidden` or `fast_cross_entropy` from `lucid_machines.kernels.fast_cross_entropy` (or `PointerCopyHead.compute_chunked_loss` when pointer copy is active).
- Use the fused primitives rather than hand-rolled PyTorch loops: `VectorisedGLA` / `fast_gla`, `RMSNorm` / `fast_rmsnorm`, `RotaryEmbedding` / `fast_rope`, `FastGELU` / `fast_swiglu`, `fast_muon`, `fast_triangular` (`use_triangular_core=True`), `fast_bf16_sr`, `fast_fp8`, `fast_nvfp4`, and `fast_lora`.

## 2. Precision Stack & Quantization (`lucid_machines/recipes/`, `model/{fp4,fp8}.py`, `runtime/capabilities.py`)
- Always probe hardware via `PrecisionCapabilities.detect(device)` before selecting precision.
- Never silently hardcode BF16-only when hardware supports higher throughput or tighter memory packing:
  - Support and expose **NVFP4** (`use_fp4=True` / `FP4Linear` / `convert_to_nvfp4` / `build_precision_context`), **MXFP8** (`build_mxfp8_precision_context`), **FP8** (`use_fp8=True` / `FP8Linear` / `build_fp8_precision_context`), and **BF16 + TF32**.
  - On Ada/Hopper/Blackwell GPUs (`SM89+` / `SM120`), prefer module-level `FP4Linear` / `FP8Linear` or Transformer Engine recipes cleanly (falling back cleanly to BF16 autocast for non-quantized ops if TE is unavailable on Windows).

## 3. Runtime, Memory & Checkpointing (`lucid_machines/runtime/`)
- Never waste VRAM or compute with blanket heuristics:
  - Match gradient checkpointing mode (`none`, `moe`, `half`, `full`) to detected VRAM instead of unconditionally recomputing every block when VRAM has headroom.
  - Use `DynamicResourceManager`, `MemoryPlanner`, `LayerStreamingEngine` (`enable_layer_streaming`), `disk_streaming`, `cuda_graph`, `enable_gradient_checkpointing`, and `torch.compile` whenever scaling model depth/experts or batch sizes beyond resident VRAM.

## 4. Optimizers, Data & Post-Training (`optim/`, `data/`, `trainer/`)
- Use `CentroidSteerOptimizer` with `use_muon=True`, `use_triangular_core=True`, `surprise_orth_blend=True`, `transport_drift_clip`, and `use_8bit_base` when VRAM-constrained.
- Use `LocalMemmapTokenDataset` / sharded `uint16` memmaps and `CURRICULUM_MIX_PRESETS` for high-throughput training, plus `ConformalCALMHaltingCalibrator`, `VerifiedReplayBuffer`, `SleepConsolidationEngine`, `GRPOHarnessTrainer`, `SelfBootstrappingRLVRTrainer`, and `SelfMutationEngine` for post-training and inference.
- Always log the detected `PrecisionCapabilities` and active acceleration stack cleanly at startup.

## 5. Verified Implemented Modules (Never Re-Implement in Python)
Complete 216-file repository audit inventory — check this map before implementing any kernel, optimizer, MoE op, memory index, runtime engine, trainer, server, or script:

### 5.1 Triton Kernel Suite (`lucid_machines/kernels/` — all 13 modules)
- `dispatcher.py`: `is_triton_available`, `is_turbo_mode_enabled`, `set_turbo_mode`, `get_kernel_backend`, `get_triton_error`, `get_kernel_telemetry`.
- `fast_bf16_sr.py`: `bf16_stochastic_round_update_`, `bf16_stochastic_round_update_batch_`.
- `fast_cross_entropy.py`: `FastChunkedCrossEntropyLoss`, `chunked_cross_entropy_from_hidden`, `fast_cross_entropy`.
- `fast_engram_hash.py`: `compute_ngram_hashes`, `fast_hash_ngrams_64_fnv` (fused FNV-1a+SplitMix64 suffix hashing), `fast_engram_ingest_chunk`, `fast_engram_lookup_batch`, `fast_engram_update_topk_chunk`.
- `fast_fp8.py`: `FastFP8Linear`, `is_fp8_available`, `fast_fp8_linear`.
- `fast_gla.py`: `fast_chunk_gla`, `fast_recurrent_gated_deltanet`, `fast_chunk_gated_deltanet` (with FLA/KDA & Triton scan dispatch).
- `fast_lora.py`: `fast_lora_forward`, `fast_lora_linear`, `fast_qkv_lora_linear`, `fast_gate_up_lora_linear` (SwiGLU gate+up base+LoRA fusion).
- `fast_muon.py`: `compute_polar_express_coeffs`, `compute_muon_update_scale`, `fast_zeropower_via_polar_express`, `fast_zeropower_via_polar_express_batched`, `fast_zeropower_via_newtonschulz5`, `fast_zeropower_via_newtonschulz5_batched`.
- `fast_nvfp4.py`: `NVFP4Linear`, `fwht_16`, `nvfp4_quantize`, `nvfp4_dequantize`, `nvfp4_dequantize_into`, `nvfp4_dequantize_3d`, `nvfp4_linear`.
- `fast_rmsnorm.py`: `FastRMSNorm`, `fast_rmsnorm`, `fast_fused_add_rmsnorm`.
- `fast_rope.py`: `fast_rope`.
- `fast_swiglu.py`: `FastSwiGLU`, `FastGELU`, `fast_swiglu`, `fast_gelu` (used inside `SwiGLUFFN` and batched `MoE_FFN`).
- `fast_triangular.py`: `fast_triangular_adamw`.

### 5.2 Native C++/CUDA ABI (`csrc/` & `lucid_machines/ops/`)
- `csrc/build_native.py`: `find_vswhere`, `find_vcvars64`, `build_windows_msvc`, `build_posix`, `build` -> compiles `lucid_machines_core.dll` (Windows) and `liblucid_machines_core.so` (WSL2/Linux).
- `csrc/engine/{api.h, engine.cpp}`, `csrc/kernels/{centroid_steer,gla,muon,norm,router,swiglu}.cu`, `csrc/graphics/{d3d_interop,vulkan_interop}.cu`.
- `lucid_machines/ops/_c_bridge.py`: `LucidMachinesConfigStruct`, `LucidMachinesStepStatsStruct`, `NativeLucidMachinesEngine`, `is_native_c_available`, `get_current_cuda_stream_ptr`, `get_native_c_info`, `c_centroid_steer_update_f32`, `c_route_tiers_f32`, `c_compute_neuron_heatmap_f32`, `c_gla_recurrent_step_f32`.
- `lucid_machines/ops/`: `centroid_steer.py` (`batched_qr`, `cholesky_qr`, `polar_stiefel_retraction`, `subspace_projection`, `batched_subspace_projection`, `triangular_steer_update`), `gla.py` (`gated_deltanet`, `gla`), `muon.py` (`muon_orthogonalize`), `norm.py` (`norm`), `router.py` (`route_tiers`), `swiglu.py` (`swiglu`).

### 5.3 Model Architecture, Surgery, Copy & Memory Stack (`lucid_machines/model/` & `universal.py`)
- `junkie_v2.py`: `JunkieV2Config`, `JunkieV2Output`, `JunkieV2Transformer` (`enable_memory_gate`, `enable_episodic_cross_attn`, `enable_calm_logit_fuser`, `enable_pointer_copy`, `move_dense_core_to_device`, `set_routed_expert_scale`), `adapt_state_dict_for_model`.
- `pointer_copy.py`: `PointerCopyHead` (causal pointer-generator copy attention + chunked log-mixture NLL + KV-cache `copy_keys`/`copy_ids`).
- `moe.py`: `RoutingResult`, `SwiGLUFFN`, `MoE_FFN` (`_GroupedLinearFn` via `torch._grouped_mm`, `_NVFP4GroupedLinearFn` for batched NVFP4 + hybrid split-plasticity `SwiGLUFFN` experts, `_get_te_grouped_linears`, `torch.bmm` capacity gather/scatter, and single-token decode for both `nn.Sequential` and `SwiGLUFFN` experts + `dense_core_only` + Block-Oja subspace stats).
- `attention.py`: `VectorisedGLA` (zero-copy packed QKVG + fused Triton decode/prefill), `HybridAttention` (GLA + Flash/SDPA blend).
- `block.py`: `TransformerBlock` (compile-safe gradient checkpointing for `none`, `moe`, `half`, `full`), `norms.py` (`RMSNorm`, `StepConditionedRMSNorm`), `rotary.py` (`RotaryEmbedding`, `rotate_half`, `apply_rotary`), `router.py` (`GumbelSoftmaxRouter`).
- `jev.py`: `JEVRoutingResult`, `JEVLatentPredictor`, `JEVObjective`, `JEVExitRouter`, `EMALatentTargetEncoder`, `CALMJEVCalibrationResult`, `DualSignalHaltingGate`, `ConformalCALMHaltingCalibrator`.
- `engram_memory.py`: `HashEngramMemory` (Tier 1 Triton flat table + Tier 3 episodic + `prefer_gpu_flat_in_train`), `DeltaNetMemoryCartridge`, `MemoryResidualGate`, `EpisodicRecord`, `build_canonical_token_map`.
- `semantic_memory.py`: `NVMeDenseSemanticIndex` (k-means IVF mmap index + `int32`-weight CUDA radix sort), `VariableSuffixMemory` (Trie/Triton FNV suffix table), `DomainCartridgeRouter`, `retrieve_rag_context`.
- `memory_cpu.py`: `CALMMemoryLogitFuser`, `DeltaNetCartridgeBank`, `JEVEpisodicCrossAttention`.
- `tensor_cartridge.py`: `compress_state_tensor`, `decompress_state_tensor`, `interference_blend_states`.
- `junkie_surgery.py`: `slice_experts_fine_grained`, `upgrade_gelu_to_fast_swiglu`, `recycle_dormant_neurons`, `activate_hybrid_deltanet_sdpa`, `upgrade_junkie_v2_to_v2_1`.
- `manifold_embedding.py` (`UniversalAdaptiveEmbedding`), `adapters.py` (`WeightTiedExitProjection`, `EarlyExitManager`, `attach_early_exits`, `generate_adaptive`), `speculative.py` (`SelfSpeculativeGenerator`), `fp4.py` (`FP4Linear`, `convert_to_nvfp4`), `fp8.py` (`FP8Linear`, `convert_to_fp8`), `config.py` (`checkpoint_fwd_ctx`, `checkpoint_bwd_ctx`, `is_checkpoint_recomputing`), `transmuter.py`, `transformer.py` (`TriuneTransformer`), `base.py` (`ModelSpec`, `TriuneModel`, `get_model_spec`, `build_model_from_spec`, `register_model`), `factory.py` (`build_model`), `zoo.py` (`load_model`), `lucid_machines/universal.py` (`DenseAttention`, `DenseMLP`, `DenseTransformerBlock`, `UniversalDenseTransformer`, `UniversalMoETransformer`, `LucidMachinesUniversalEngine`, `upgrade_model`).

### 5.4 Optimizers, Precision Recipes & Data (`optim/`, `recipes/`, `data/`, `configs/`)
- `optim/`: `centroid.py` (`CentroidSteerOptimizer`, `fast_subspace_projection`, `profile_rank_sensitivity`), `muon.py` (`Muon`, `zeropower_via_newtonschulz5`), `manifold.py` (`LowSpaceWeightProjector`, `UnitaryManifoldOptimizer`), `factory.py` (`build_optimizer`), `centroid_steer.py`.
- `recipes/`: `bf16.py` (`bf16_autocast`), `fp8.py` (`build_fp8_precision_context`), `mxfp8.py` (`build_mxfp8_precision_context`), `nvfp4.py` (`build_precision_context`).
- `data/`: `chat_format.py` (`format_conversation`, `build_assistant_only_loss_example`, `strip_stop_sequences`), `dataloader.py` (`CyclingDataLoader`, `AsyncDevicePrefetcher`), `dataset.py` (`TokenStreamDataset`, `WeightedMultiStreamDataset`, `LocalMemmapTokenDataset`, `parse_dataset_mix`, `build_dataloader`), `dynamic_tokenizer.py` (`DynamicTokenizer`, `DynamicTokenizerOutput`), `tokenizer.py` (`PurePythonBPETokenizer`, `bytes_to_unicode`, `load_tokenizer`, `build_tokenizer`).
- `configs/config.py`: `default_config`, `build_config`, `validate_config`.

### 5.5 Runtime, Memory Streaming & Parallelism (`lucid_machines/runtime/` & `utils/`)
- `capabilities.py` (`PrecisionCapabilities`), `cuda_graph.py` (`CUDAGraphEngine`), `disk_streaming.py` (`DiskNVFP4StreamingEngine`, `build_nvfp4_disk_cache`, `load_disk_streamed_model`), `streaming.py` (`StreamingConfig`, `LayerStreamingEngine`, `enable_layer_streaming`, `apply_layer_streaming_if_requested`).
- `parallel_engine.py` (`GLAPipelineBlock`, `MoERoutingBlock`, `ParallelEngine`), `staging.py` (`StagingBuffer`, `FP8StagingBuffer`, `NVFP4StagingBuffer`, `ParameterStager`), `vram.py` (`VRAMProfiler`, `AutoOffloader`), `memory_planner.py` (`MemoryEstimate`, `MemoryPlanner`), `resource_manager.py` (`HardwareProfile`, `FeasibilityAssessment`, `AllotmentPlan`, `LiveVRAMMonitor`, `DynamicResourceManager`).
- `gguf_loader.py` (`load_gguf_hf_model`, `read_gguf_directory`), `model_scanner.py` (`scan_pc_models`, `inspect_model_spec_for_upgrade`), `neuron_scope.py` (`NeuronScope`), `sandbox.py` (`PythonSandbox`).
- `utils/`: `device.py` (`device_diagnostic`), `seed.py` (`seed_everything`).

### 5.6 Trainers, Post-Training, Reasoning & Self-Evolution (`lucid_machines/trainer/` & `callbacks/`)
- `copy_reading_curriculum.py` (`generate_cognitive_copy_examples`), `open_book_memory.py` (`compute_jev_memory_infonce`, `build_distractor_hardened_episodic_batch`).
- `tool_reasoning.py` (`SafeMathCodeSandbox`, `ToolIntegratedReasoningEngine`, `extract_final_answer`, `execute_closed_tool_tags`), `verifier_search.py` (`safe_verify_math_trace`, `select_verifier_guided_trace`), `jev_tree_search.py` (`JEVStepNode`, `JEVSurpriseTreeSearcher`).
- `rlvr_selfplay.py` (`ProgrammaticOriginalTaskGenerator`, `SelfBootstrappingRLVRTrainer`), `grpo.py` (`VerifiableTask`, `GRPOHarnessTrainer`, `default_verifiable_task_bank`, `verify_rollout`), `junkie_evolution.py` (`ProgrammaticSample`, `ProgrammaticTaskGenerator`, `VerifiedReplayBuffer`, `SleepConsolidationEngine`), `self_mutation.py` (`SelfMutationEngine`).
- `finetune.py` (`LoRALayer`, `LoRAConfig`, `TriuneFineTuner`, `export_adapter`, `merge_adapter_checkpoint`), `distributed.py` (`DistributedTrainingEngine`, `wrap_distributed_model`), `evaluation.py` (`evaluate_multiple_choice_tasks`, `evaluate_mqar`, `run_zero_shot_eval`), `checkpoint.py`, `scheduler.py`, `engine.py` (`TrainingEngine`), `trainer.py` (`Trainer`), `callbacks.py` (`install_checkpoint_signal_handlers`), `logger.py` (`NullLogger`, `WandbLogger`).
- `lucid_machines/callbacks/`: `base.py`, `events.py`, `telemetry.py`.

### 5.7 Serving, Export, Agents, Plugins & CLI (`api/`, `export/`, `agents/`, `execution/`, `plugins/`, `modules/`)
- `export/`: `junkie_hf_export.py` (`export_junkie_v2_to_huggingface`), `exporter.py` (`export_safetensors`, `export_gguf`, `export_onnx`, `export_model`), `hf_compat.py` (`export_to_huggingface`), `vllm_bridge.py` (`build_vllm_serving_config`, `export_vllm_bundle`).
- `api/`: `server.py` (`create_app`, `run_server`), `routes.py`, `srsm.py` (`SessionRecurrentStateManager`, `ServingRequestQueue`), `telemetry_helpers.py`, `workspace_routes.py` (`WorkspaceManager`).
- `chat.py` (`JunkieChatSession`), `chat_store.py`, `engine_client.py` (`kcx engine` local Studio HTTP bridge), `inference.py` (`build_junkie_v2_from_checkpoint`, `load_model_for_inference`, `generate_response`, `IncrementalStreamingDecoder`), `cli.py`, `cli_ui.py`, `desktop.py`, `packaging.py`, `profiling.py`.
- `agents/`: `engine.py` (`Agent`, `MultiAgentOrchestrator`, `AgentHarness`), `loops.py` (`StuckLoopDetector`, `ApprovalGateManager`, `TrainingSupervisor`, `AgentLoopManager`), `memory.py` (`AgentMemoryStore`), `context_index.py` (`WorkspaceContextIndex`), `personas.py`, `providers.py`, `skills.py`, `tools.py` (`ToolRegistry`, `build_integrated_toolbelt`).
- `execution/dag.py` (`DAGParser`, `ExecutionEngine`), `plugins/`: `loader.py`, `node_schema.py`, `registry.py` (`NodeRegistry`), `modules/`: `github_client.py` (`RepoSearchClient`), `manager.py` (`ModuleManager`), `custom_loss_nodes.py` (`FocalCrossEntropyLoss`, `CentroidBalanceLoss`).

### 5.8 Active Pipelines, Dataset Builders & Benchmark Suite (`scripts/`)
- **Orchestration:** `chain_v5_cognitive_upgrade.sh`, `chain_v5_laptop_turbo.sh`, `chain_v5_master_frontier.sh`, `download_elite_curriculum.sh`.
- **Training & Surgery:** `heal_and_grpo_junkie_v2_1.py`, `train_junkie_v4_chat_sft.py`, `train_junkie_v4_rlvr.py`, `evolve_junkie_v2.py`, `expand_depth.py`, `train.py`, `train_grpo_harness.py`, `train_junkie_v2.py`, `rescue_checkpoint.py`.
- **Dataset & Memory Builders:** `build_cognitive_copy_dataset.py`, `build_semantic_memory_pack.py`, `build_original_tir_sft.py`, `build_human_chat_sft.py`, `build_reasoning_sft_corpus.py`, `build_dynamic_vocab.py`, `compact_cartridge_bank.py`, `ingest_memory.py`, `prepare_local_dataset.py`, `tokenizer.py`.
- **Serving, Eval, Export & Leaderboards:** `serve_junkie_openai.py`, `benchmark_openai_endpoint.py`, `prepare_leaderboard_submissions.py`, `eval_downstream.py`, `export_junkie_hf.py`, `validate_junkie_v2.py`, `chat.py`, `chat_junkie.py`, `launch_studio.py`, `profile_model.py`, `generate_junkie_charts.py`, `sign_plugin_manifest.py`, plus `benchmark_*.py` suite (`run_all_benchmarks.py`, `benchmark_full_model_e2e.py`, `benchmark_associative_recall.py`, `benchmark_million_throughput.py`, `benchmark_parallelism.py`, `benchmark_competitors.py`, `benchmark_convergence_100_steps.py`, `benchmark_moe_convergence_100_steps.py`, `benchmark_cuda_graph.py`, `benchmark_layer_streaming.py`, `benchmark_long_context.py`, `benchmark_optimizer_suite.py`, `benchmark_dynamic_exits.py`, `benchmark_inference.py`, `benchmark_full_matrix_comparison.py`, `bench_studio_fps_8192.py`).
