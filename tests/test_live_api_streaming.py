"""Test suite verifying Hugging Face streaming dataset integration, BYOK authentication,
and zero-dummy-phrase training steps with RealPyTorchEngineState and FastAPI routes.
"""

import io
import json
import os
import tempfile
from contextlib import ExitStack
from unittest.mock import patch

os.environ["LUCID_MACHINES_TESTING"] = "1"
import sys
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from lucid_machines.api.routes import module_manager, pytorch_state, router


class TestLiveApiStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Do not overwrite user credentials or send them with public dataset tests.
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(vars(pytorch_state), vars(type(pytorch_state)()), clear=True))
        pytorch_state.reconfigure_architecture("triune-small", instantiate_model=True)
        stack.enter_context(
            patch.dict(os.environ, HF_TOKEN="", HUGGING_FACE_HUB_TOKEN="", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        )
        stack.enter_context(patch.object(pytorch_state, "hf_token", ""))
        stack.enter_context(patch.object(module_manager, "get_config", return_value={}))
        stack.enter_context(patch.object(module_manager, "save_config"))
        if os.getenv("LUCID_TEST_LIVE_HF") != "1":

            def rows(request, **kwargs):
                assert request.full_url.startswith("https://datasets-server.huggingface.co/rows?")
                assert not request.has_header("Authorization")
                return io.BytesIO(
                    json.dumps(
                        {
                            "rows": [
                                {
                                    "row": {
                                        "text": f"Page {i}. A robin flew across the garden and landed beside the pond. "
                                        * 32
                                    }
                                }
                                for i in range(100)
                            ]
                        }
                    ).encode()
                )

            stack.enter_context(patch("urllib.request.urlopen", side_effect=rows))
        cls.app = FastAPI()
        cls.app.include_router(router)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        pytorch_state.stop_prefetch_worker()

    def test_01_byok_save_and_test(self):
        """Verify saving and testing Hugging Face token via BYOK endpoints."""
        # 1. Test invalid token format
        res = self.client.post("/v1/byok/test", json={"provider": "huggingface", "key": "short"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "invalid")
        self.assertIn("hf_", data["message"])

        # 2. Test valid-format token (offline / format check)
        dummy_hf_token = "hf_testtoken1234567890abcdefghijklmnopqrstuvwxyz"
        save_res = self.client.post("/v1/byok/save", json={"keys": {"huggingface": dummy_hf_token}})
        self.assertEqual(save_res.status_code, 200)
        self.assertEqual(pytorch_state.hf_token, dummy_hf_token)
        self.assertEqual(os.environ.get("HF_TOKEN"), dummy_hf_token)

    def test_02_stream_connect_hf_dataset(self):
        """Exercise the REST reader, tokenizer and buffer. Opt in to live TinyStories with LUCID_TEST_LIVE_HF=1."""
        res = self.client.post(
            "/v1/datasets/stream/connect",
            json={"dataset_name": "roneneldan/TinyStories", "split": "train", "text_column": "text"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        print("\n[HF Stream Connect Result]:", data)
        self.assertEqual(data["status"], "success")
        self.assertTrue(data["is_streaming"])
        self.assertEqual(data["text_column"], "text")
        self.assertGreaterEqual(data["buffered_chunks"], 1)
        self.assertTrue(len(data["sample_preview"]) > 0)
        # Ensure it's not any of the hardcoded dummy sentences!
        dummy_markers = [
            "Triune transformer achieves state-of-the-art",
            "Synthetic text generation",
            "Vectorised GLA attention",
        ]
        for marker in dummy_markers:
            self.assertNotIn(marker, data["sample_preview"])

    def test_03_stream_status_endpoint(self):
        """Verify GET /v1/datasets/stream/status returns active streaming telemetry."""
        res = self.client.get("/v1/datasets/stream/status")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        print("\n[Stream Status]:", data)
        self.assertTrue(data["is_streaming"])
        self.assertEqual(data["dataset_name"], "roneneldan/TinyStories")
        self.assertGreaterEqual(data["buffered_chunks"], 1)
        self.assertTrue(data["hf_token_configured"])

    def test_04_training_step_uses_streamed_tokens(self):
        """Verify POST /v1/training/step consumes from the streaming buffer and updates batch preview."""
        pytorch_state.is_streaming_hf = True
        pytorch_state.dataset_name = "roneneldan/TinyStories"
        pytorch_state.lazy_init_model()
        initial_tokens = pytorch_state.tokens_trained
        step_res = self.client.post("/v1/training/step")
        self.assertEqual(step_res.status_code, 200)
        step_data = step_res.json()
        print("\n[Training Step Result]:", step_data)
        self.assertIn("loss", step_data)
        self.assertIn("batch_preview", step_data)
        self.assertEqual(step_data["dataset_name"], "roneneldan/TinyStories")
        self.assertGreater(step_data["tokens_trained"], initial_tokens)
        self.assertTrue(len(step_data["batch_preview"]) > 0)

    def test_05_inference_only_model_cannot_start_training(self):
        with patch.object(pytorch_state, "optimizer", None):
            for action in ("start", "step"):
                response = self.client.post(f"/v1/training/{action}")
                self.assertEqual(response.status_code, 409)
                self.assertIn("trainable", response.json()["detail"])

    def test_06_cache_then_activate(self):
        from pathlib import Path

        pytorch_state.load_tokenizer()
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as root, patch("datasets.load_dataset") as load:
            try:
                os.chdir(root)
                load.return_value = [{"story": "A robin landed on the roof. " * 256}] * 3
                payload = dict(dataset_name="example/stories", split="validation", rows=2, text_column="story")
                with patch.object(pytorch_state, "hf_token", "test-only"):
                    cached = self.client.post("/v1/datasets/cache", json=payload).json()
                    self.assertEqual(load.call_args.kwargs["token"], "test-only")
                    self.assertEqual(cached["rows"], 2)
                    self.assertTrue(self.client.post("/v1/datasets/cache", json=payload).json()["reused"])
                    load.assert_called_once()
                self.assertEqual(
                    self.client.get("/v1/datasets/stream/status").json()["dataset_name"], "roneneldan/TinyStories"
                )
                response = self.client.post("/v1/datasets/select", json={"dataset_path": cached["path"]})
                self.assertEqual(response.status_code, 200, response.text)
                status = self.client.get("/v1/datasets/stream/status").json()
                self.assertFalse(status["is_streaming"])
                self.assertEqual(status["dataset_name"], cached["name"])
                self.assertEqual(status["buffered_chunks"], 0)
                load.side_effect = RuntimeError("private signed URL")
                failed = self.client.post("/v1/datasets/cache", json={**payload, "rows": 3})
                self.assertEqual(failed.status_code, 422)
                self.assertNotIn("private signed URL", failed.text)
                self.assertEqual(pytorch_state.dataset_name, cached["name"])
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    res = unittest.main(exit=False)
    pytorch_state.stop_prefetch_worker()
    import os

    os._exit(0 if res.result.wasSuccessful() else 1)
