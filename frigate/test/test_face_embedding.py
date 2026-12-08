"""Tests for picking the face embedding model and its device."""

import unittest
from unittest.mock import MagicMock, patch

from frigate.embeddings.onnx import face_embedding


def _load(model_size: str, device: str | None):
    config = MagicMock()
    config.model_size = model_size
    config.device = device

    with (
        patch.object(face_embedding, "get_optimized_runner") as runner,
        patch.object(face_embedding.os.path, "exists", return_value=True),
    ):
        embedding = face_embedding.ArcfaceEmbedding(config)
        # Verify the lazy runner helper forwards the resolved device and type
        embedding._load_model_and_utils()

    return embedding, runner.call_args


class TestFaceEmbeddingModel(unittest.TestCase):
    def test_small_runs_mobilefacenet_on_the_cpu(self):
        embedding, call = _load("small", "0")

        self.assertEqual(embedding.model_file, "mobilefacenet.onnx")
        self.assertEqual(embedding.device, "CPU")
        self.assertEqual(call.kwargs["device"], "CPU")
        self.assertEqual(call.kwargs["model_type"], "mobilefacenet")

    def test_large_runs_arcface_on_the_gpu(self):
        embedding, call = _load("large", None)

        self.assertEqual(embedding.model_file, "arcface.onnx")
        self.assertEqual(embedding.device, "GPU")
        self.assertEqual(call.kwargs["device"], "GPU")

    def test_device_override_applies_to_the_large_model(self):
        embedding, call = _load("large", "1")

        self.assertEqual(embedding.device, "1")
        self.assertEqual(call.kwargs["device"], "1")


if __name__ == "__main__":
    unittest.main()
