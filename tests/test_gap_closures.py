"""Unit and regression tests for gap-closure hardening across CALM, C ABI streams, Grassmann transport, and downstream eval."""

from __future__ import annotations

import math
from inspect import signature
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import torch

from lucid_machines.data.tokenizer import load_tokenizer
from lucid_machines.model.transformer import TriuneTransformer
from lucid_machines.ops._c_bridge import (
    NativeLucidMachinesEngine,
    _sync_pytorch_cuda_stream,
    get_current_cuda_stream_ptr,
)
from lucid_machines.optim.centroid import CentroidSteerOptimizer
from scripts.eval_downstream import evaluate_model_on_tasks


def test_model_eject_rejects_busy_engine_and_releases_active_weights(monkeypatch):
    from fastapi.testclient import TestClient

    from lucid_machines.api import routes
    from lucid_machines.api.server import create_app
    from lucid_machines.runtime import model_scanner

    state = SimpleNamespace(
        worker_lock=Lock(),
        is_training=False,
        active_generation_cancel=None,
        active_runtime="pytorch",
        active_checkpoint="example.pt",
        active_adapter={"name": "example"},
        model_ejected=False,
        model=object(),
        weights_loaded=True,
    )

    def release():
        state.model = None
        state.weights_loaded = False

    state._release_active_model_vram = release
    monkeypatch.setattr(routes, "pytorch_state", state)
    monkeypatch.setattr(routes.srsm, "clear", lambda: None)
    kwargs = {"client": ("127.0.0.1", 53000)} if "client" in signature(TestClient).parameters else {}
    client = TestClient(create_app(), base_url="http://localhost", **kwargs)
    try:
        with state.worker_lock:
            assert client.post("/v1/models/unload").status_code == 409
            assert state.weights_loaded
        result = client.post("/v1/models/unload")
        assert result.status_code == 200
        assert result.json() == {"status": "unloaded", "weights_loaded": False}
        assert state.model is None and state.active_checkpoint is None and state.active_adapter is None
        assert state.model_ejected

        state.active_runtime = "ollama"
        state.ollama_model_tag = "example:latest"
        state.weights_loaded = True
        calls = []
        monkeypatch.setattr(model_scanner, "unload_ollama_model", calls.append)
        assert client.post("/v1/models/unload").status_code == 200
        assert calls == ["example:latest"]
        assert state.ollama_model_tag is None and not state.weights_loaded
    finally:
        client.close()


def test_junkie_model_id_uses_metadata_then_checkpoint_label() -> None:
    from lucid_machines.api.routes import _derive_junkie_model_id

    assert _derive_junkie_model_id({"preset": "junkie-v5-custom"}) == "junkie-v5-custom"
    assert _derive_junkie_model_id({"model_config": {"name": "Junkie Chat"}}) == "Junkie Chat"
    labelled = _derive_junkie_model_id(
        {"stage": "junkie_v4_original_rlvr"},
        "checkpoints/junkie_v5_usable_rlvr/junkie_v4_final.pt",
    )
    assert "junkie" in labelled.lower()
    assert labelled != "junkie-v2"
    assert _derive_junkie_model_id({"stage": "sft_stage"}) == "sft_stage"


def test_unloaded_session_state_skips_startup_restore_but_legacy_restores(tmp_path, monkeypatch) -> None:
    from lucid_machines.api.routes import RealPyTorchEngineState

    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "last.pt").write_bytes(b"placeholder")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LUCID_MACHINES_TESTING", "0")
    monkeypatch.setenv("TRIUNE_TESTING", "0")
    monkeypatch.delenv("LUCID_MACHINES_DEFER_STARTUP_RESTORE", raising=False)

    def make_state():
        restored_targets = []
        state = SimpleNamespace(
            step=0,
            active_checkpoint="last.pt",
            active_adapter=None,
            dataset_name="synthetic",
            dataset_path="",
            dataset_type="synthetic",
            hf_dataset_name=None,
            is_streaming_hf=False,
            hf_stream_offset=0,
            batch_size=4,
            seq_len=64,
            grad_accum_steps=2,
            gpu_offload_pct=100,
            gpu_layers=2,
            precision="bf16",
            active_model_id="triune-small",
            active_project="test",
            architecture_spec={},
            depth_mode="dynamic",
            lr_peak=None,
            warmup_steps=0,
            lr_cycle_steps=50000,
            config={},
            history=[],
            last_loss=None,
            last_exit_usage=None,
            logs=[],
            total_tokens_trained=0,
            tokens_trained=0,
            model_ejected=False,
            lr_schedule=lambda _cfg, _step: 0.0,
            _restore_startup_checkpoint=lambda p: restored_targets.append(p),
        )
        return state, restored_targets

    import json

    session_path = tmp_path / "checkpoints" / "session_state.json"
    session_path.write_text(
        json.dumps(
            {
                "weights_loaded": False,
                "model_ejected": True,
                "active_checkpoint": "last.pt",
                "step": 12,
            }
        ),
        encoding="utf-8",
    )
    state, restored = make_state()
    RealPyTorchEngineState._restore_persisted_session_state(state)
    assert restored == []
    assert state.model_ejected is True
    assert state.step == 12

    # Legacy state files without an explicit weights_loaded flag still restore.
    session_path.write_text(json.dumps({"active_checkpoint": "last.pt", "step": 3}), encoding="utf-8")
    state2, restored2 = make_state()
    RealPyTorchEngineState._restore_persisted_session_state(state2)
    assert len(restored2) == 1


def _tiny_triune(vocab_size: int = 128) -> TriuneTransformer:
    torch.manual_seed(7)
    return TriuneTransformer(
        vocab_size=vocab_size,
        hidden_dim=64,
        num_layers=5,
        num_heads=4,
        head_dim=16,
        num_experts=4,
        top_k_experts=1,
        router_prefix_layers=1,
        reflex_exit_layer=2,
        limbic_exit_layer=3,
    )


def test_calm_online_entropy_guard_preserves_static_and_raises_tau_on_ood() -> None:
    model = _tiny_triune(vocab_size=128)
    model.eval()
    x = torch.randint(0, 128, (2, 16))

    # 1. Static CALM (beta=0.0) leaves threshold unchanged at 0.05 even under high entropy
    logits_static, _ = model(x, exit_policy="calm", confidence_threshold=0.05, calm_entropy_beta=0.0)
    stats_static = model.last_calm_compaction_stats
    assert stats_static["effective_threshold"] == 0.05
    assert logits_static.shape == (2, 16, 128)

    # 2. Online entropy guard (beta=0.5) against low calib entropy threshold forces eff_threshold strictly upward
    model.reset_calm_entropy()
    logits_guarded, _ = model(
        x,
        exit_policy="calm",
        confidence_threshold=0.05,
        calm_entropy_beta=0.5,
        calm_calib_entropy=0.10,
        calm_entropy_ema_decay=0.5,
    )
    stats_guarded = model.last_calm_compaction_stats
    assert stats_guarded["reflex_entropy_mean"] > 1.0
    assert stats_guarded["effective_threshold"] > 0.05
    assert logits_guarded.shape == (2, 16, 128)


def test_c_bridge_stream_helpers_and_sync() -> None:
    ptr = get_current_cuda_stream_ptr(0)
    assert isinstance(ptr, int)
    assert ptr >= 0
    _sync_pytorch_cuda_stream(0)

    # Instantiate native engine wrapper if binary present (safe no-op otherwise) and call step() without crash
    eng = NativeLucidMachinesEngine(vocab_size=128, hidden_dim=64, num_layers=4, num_heads=4, head_dim=16)
    res = eng.step(batch_size=2, seq_len=8)
    assert isinstance(res, dict)
    assert "ok" in res
    eng.close()


def test_centroidsteer_grassmann_drift_telemetry_and_trust_region_damping() -> None:
    torch.manual_seed(11)
    model = _tiny_triune(vocab_size=128)

    def _run_rotation(clip_val: float | None):
        torch.manual_seed(11)
        m = _tiny_triune(vocab_size=128)
        opt = CentroidSteerOptimizer(
            model=m,
            lr=1e-3,
            rank=8,
            update_gap=50,
            steer_scale=1.0,
            steer_update_gap=1,
            steer_mode="upgraded",
            num_steer_dirs=2,
            use_muon=True,
            transport_drift_clip=clip_val,
        )
        for step in range(4):
            # Shift input token distribution sharply on step 2 to drive subspace rotation
            lo = 0 if step < 2 else 64
            hi = 64 if step < 2 else 128
            bx = torch.randint(lo, hi, (3, 16))
            by = torch.randint(lo, hi, (3, 16)).reshape(-1)
            opt.zero_grad()
            logits, _ = m(bx, force_depth=2)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 128), by)
            loss.backward()
            opt.step()
        return opt.get_telemetry()["grassmann_transport"], m

    tel_noclip, m_noclip = _run_rotation(None)
    assert tel_noclip["events"] > 0
    assert tel_noclip["drift_max"] >= tel_noclip["drift_mean"] >= 0.0
    assert tel_noclip["damped_events"] == 0
    assert tel_noclip["drift_clip"] is None

    tel_clipped, m_clipped = _run_rotation(0.05)
    assert tel_clipped["events"] > 0
    assert tel_clipped["damped_events"] > 0
    assert tel_clipped["drift_clip"] == 0.05
    for p in m_clipped.parameters():
        assert torch.isfinite(p).all()


def test_resume_downstream_after_interruption(tmp_path, monkeypatch):
    import pytest

    from scripts import eval_downstream as ev

    tok = load_tokenizer(Path("triune_tokenizer.json"))
    model = _tiny_triune(vocab_size=tok.get_vocab_size())
    path = tmp_path / "report.json.partial"
    options = dict(tasks=["synthetic_mc"], modes=["reflex", "cortex"], max_samples=2)
    reference = ev.evaluate_model_on_tasks(model, tok, **options)
    write = ev._atomic_report
    writes = []

    def interrupt(file, data):
        write(file, data)
        writes.append(list(data["modes"]))
        if len(writes) == 1:
            raise InterruptedError

    monkeypatch.setattr(ev, "_atomic_report", interrupt)
    with pytest.raises(InterruptedError):
        ev.evaluate_model_on_tasks(model, tok, **options, progress_path=path, resume_key="same")
    with pytest.raises(ValueError, match="Incompatible"):
        ev.evaluate_model_on_tasks(model, tok, **options, progress_path=path, resume_key="changed")
    resumed = ev.evaluate_model_on_tasks(model, tok, **options, progress_path=path, resume_key="same")
    assert writes == [["reflex"], ["reflex", "cortex"]]
    for report in (reference, resumed):
        for mode in report["modes"].values():
            mode.pop("elapsed_s")
    assert reference == resumed


def test_eval_downstream_offline_harness(tmp_path: Path) -> None:
    tok = load_tokenizer(Path("triune_tokenizer.json"))
    vocab = tok.get_vocab_size()
    model = _tiny_triune(vocab_size=vocab)
    report = evaluate_model_on_tasks(
        model,
        tok,
        tasks=["synthetic_mc"],
        modes=["cortex", "limbic", "reflex", "calm", "calm_entropy_guard"],
        max_samples=4,
        calm_tau=0.20,
        calm_entropy_beta=0.25,
        calm_calib_entropy=1.0,
    )
    assert report["tasks"] == ["synthetic_mc"]
    for mode in ("cortex", "limbic", "reflex", "calm", "calm_entropy_guard"):
        m = report["modes"][mode]
        assert 0.0 <= m["macro_acc"] <= 1.0
        assert not math.isnan(m["theoretical_flop_savings_pct"])
    assert report["modes"]["calm_entropy_guard"]["mean_effective_tau"] >= report["modes"]["calm"]["mean_effective_tau"]
