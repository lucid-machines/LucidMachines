import io
import json
import sys
from unittest.mock import Mock

import pytest

from lucid_machines import runtime_setup as runtime
from lucid_machines import updates


def test_cuda_channels_and_driver_limits():
    assert runtime.cuda_channels("CUDA UMD Version: 13.5", "12.0", "auto") == ["cu132", "cu130", "cu128"]
    assert runtime.cuda_channels("CUDA Version: 12.8", "12.0", "auto") == ["cu128"]
    assert runtime.cuda_channels("CUDA Version: 13.2", "6.1", "auto")[0] == "cu126"
    assert runtime.cuda_channels("CUDA Version: 12.4", "8.6", "12.1") == ["cu121"]
    for driver, devices in [("12.6", "12.0"), ("13.2", "6.1\n12.0")]:
        with pytest.raises(RuntimeError):
            runtime.cuda_channels("CUDA Version: " + driver, devices, "auto")


def test_healthy_runtime_is_never_reinstalled(monkeypatch):
    monkeypatch.setattr(runtime, "target", lambda choice: "cuda")
    monkeypatch.setattr(runtime, "probe", lambda *args: Mock(returncode=0, stdout="verified"))
    monkeypatch.setattr(runtime.subprocess, "run", Mock(side_effect=AssertionError))
    runtime.provision("python")


def test_missing_gpu_wheel_does_not_silently_install_cpu(monkeypatch):
    monkeypatch.setattr(runtime, "target", lambda choice: "cuda")
    monkeypatch.setattr(runtime, "probe", lambda *args: Mock(returncode=1, stderr="missing torch"))
    monkeypatch.setattr(runtime, "smi", lambda *args: "12.0" if args else "CUDA Version: 12.8")
    run = Mock(return_value=Mock(returncode=1))
    monkeypatch.setattr(runtime.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="cu128"):
        runtime.provision("python")
    run.assert_called_once()
    assert "--dry-run" in run.call_args.args[0]


def release(monkeypatch, tag="v1.10.0", digest="sha256:" + "a" * 64):
    data = {"tag_name": tag, "assets": [
        {"name": "lucid_machines-1.10.0-py3-none-any.whl", "digest": digest,
         "browser_download_url": "https://example.invalid/not-trusted"}
    ]}
    monkeypatch.setattr(updates, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(data).encode()))
    monkeypatch.setattr(updates, "__version__", "1.9.0")
    return updates.check_update()


def test_upgrade_uses_current_python_and_pinned_github_wheel(monkeypatch, tmp_path):
    info = release(monkeypatch)
    assert info["available"]
    monkeypatch.setattr(updates, "__file__", str(tmp_path / "lucid_machines" / "updates.py"))
    run = Mock()
    monkeypatch.setattr(updates.subprocess, "run", run)
    updates.install_update(info)
    run.assert_called_once_with([sys.executable, "-m", "pip", "install", "--upgrade",
        updates.RELEASES + "/download/v1.10.0/lucid_machines-1.10.0-py3-none-any.whl#sha256=" + "a"*64], check=True)
    (tmp_path / "pyproject.toml").touch()
    with pytest.raises(RuntimeError, match="Source"):
        updates.install_update(info)
    assert run.call_count == 1


def test_update_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(updates, "__file__", str(tmp_path / "lucid_machines" / "updates.py"))
    for tag in ("v1.9.0", "v1.8.0"):
        assert not release(monkeypatch, tag)["available"]
    with pytest.raises(ValueError):
        release(monkeypatch, "v1.10.0-rc1")
    for digest in (None, "sha256:abc"):
        with pytest.raises(RuntimeError, match="verified"):
            updates.install_update(release(monkeypatch, digest=digest))


def test_offline_launcher(monkeypatch):
    monkeypatch.delenv("LUCID_MACHINES_TESTING", raising=False)
    monkeypatch.delenv("LUCID_NO_UPDATE_CHECK", raising=False)
    offline = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(updates, "check_update", offline)
    updates.notify(pytest.fail)
    monkeypatch.setenv("LUCID_NO_UPDATE_CHECK", "1")
    updates.notify(pytest.fail)
    offline.assert_called_once()
