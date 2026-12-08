"""Tests for legacy tokenizer migration and native Rust semantic embedding RPC wiring."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from frigate.detectors.detection_runners import (
    clear_loaded_devices,
    snapshot_loaded_devices,
)
from frigate.detectors.enrichment_client import EnrichmentClient
from frigate.embeddings.onnx import (
    jina_v1_embedding,
    jina_v2_embedding,
)
from frigate.embeddings.onnx.base_embedding import (
    TOKENIZER_FILE,
    migrate_legacy_tokenizer,
)
from frigate.embeddings.onnx.jina_v1_embedding import (
    JinaV1ImageEmbedding,
    JinaV1TextEmbedding,
)
from frigate.embeddings.onnx.jina_v2_embedding import JinaV2Embedding
from frigate.test.test_enrichment_client import MockEnrichmentServer


def _save_tokenizer(path: str) -> None:
    """Save a minimal valid HuggingFace tokenizer.json."""
    doc = {
        "version": "1.0",
        "truncation": {"max_length": 3},
        "padding": {"pad_id": 7, "pad_token": "[PAD]"},
        "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3, "[PAD]": 7},
            "unk_token": "[UNK]",
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


class TestMigrateLegacyTokenizer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.target = os.path.join(self.dir, TOKENIZER_FILE)
        self.legacy_dir = os.path.join(self.dir, "tokenizer")
        os.makedirs(os.path.join(self.legacy_dir, "models--jinaai--jina-clip-v1"))
        self.legacy_file = os.path.join(self.legacy_dir, TOKENIZER_FILE)

    def test_moves_saved_tokenizer_into_place(self):
        _save_tokenizer(self.legacy_file)
        with open(self.legacy_file, encoding="utf-8") as f:
            saved = f.read()

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        with open(self.target, encoding="utf-8") as f:
            self.assertEqual(f.read(), saved)

    def test_unreadable_saved_tokenizer_is_dropped(self):
        with open(self.legacy_file, "w", encoding="utf-8") as f:
            f.write('{"version": "1.0", "trunc')

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        self.assertFalse(os.path.exists(self.target))

    def test_tokenizer_missing_model_key_is_dropped(self):
        with open(self.legacy_file, "w", encoding="utf-8") as f:
            json.dump({"version": "1.0"}, f)

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        self.assertFalse(os.path.exists(self.target))

    def test_keeps_an_existing_tokenizer(self):
        _save_tokenizer(self.legacy_file)
        with open(self.target, "w", encoding="utf-8") as f:
            f.write("current")

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        with open(self.target, encoding="utf-8") as f:
            self.assertEqual(f.read(), "current")

    def test_nothing_to_migrate(self):
        shutil.rmtree(self.legacy_dir)
        migrate_legacy_tokenizer(self.dir)
        self.assertEqual(os.listdir(self.dir), [])


class TestSemanticEmbeddingsRpc(unittest.TestCase):
    def setUp(self):
        clear_loaded_devices()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.socket_path = os.path.join(self.tmp.name, "enrichment.sock")
        self.server = MockEnrichmentServer(self.socket_path, device="CUDA")
        self.addCleanup(self.server.stop)
        self.client = EnrichmentClient(self.socket_path, connect_timeout=3.0)
        self.addCleanup(self.client.close)
        self.cache_dir = os.path.join(self.tmp.name, "model_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.requestor = MagicMock()

    def _populate_v1_files(self) -> str:
        model_dir = os.path.join(self.cache_dir, "jinaai/jina-clip-v1")
        os.makedirs(model_dir, exist_ok=True)
        for name in (
            "text_model_fp16.onnx",
            "vision_model_quantized.onnx",
            "preprocessor_config.json",
        ):
            with open(os.path.join(model_dir, name), "wb") as f:
                f.write(b"{}")
        _save_tokenizer(os.path.join(model_dir, TOKENIZER_FILE))
        return model_dir

    def _populate_v2_files(self) -> str:
        model_dir = os.path.join(self.cache_dir, "jinaai/jina-clip-v2")
        os.makedirs(model_dir, exist_ok=True)
        for name in ("model_quantized.onnx", "preprocessor_config.json"):
            with open(os.path.join(model_dir, name), "wb") as f:
                f.write(b"{}")
        _save_tokenizer(os.path.join(model_dir, TOKENIZER_FILE))
        return model_dir

    def test_jina_v1_text_and_vision_delegate_to_rust_and_reload(self):
        model_dir = self._populate_v1_files()
        with patch.object(jina_v1_embedding, "MODEL_CACHE_DIR", self.cache_dir):
            text_emb = JinaV1TextEmbedding(
                "small", self.requestor, device="CPU", client=self.client
            )
            vision_emb = JinaV1ImageEmbedding(
                "small", self.requestor, device="GPU", client=self.client
            )

        self.assertNotIn("tokenizers", sys.modules)
        devices = snapshot_loaded_devices()
        self.assertEqual(
            devices[os.path.join(model_dir, "text_model_fp16.onnx")],
            ("jina_v1", "CUDA"),
        )
        self.assertEqual(
            devices[os.path.join(model_dir, "vision_model_quantized.onnx")],
            ("jina_v1", "CUDA"),
        )

        # Text batch
        res = text_emb(["cat", "doggy"])
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0].shape, (768,))
        self.assertEqual(res[0][0], 3.0)
        self.assertEqual(res[1][0], 5.0)

        # Raw bytes pass straight through; PIL Image and ndarray are encoded as PNG bytes
        raw_jpeg = b"\xff\xd8\xff\xe0fakejpeg"
        pil_rgba = Image.new("RGBA", (16, 16), (10, 20, 30, 0))
        arr_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        vis_res = vision_emb([raw_jpeg, pil_rgba, arr_rgb])
        self.assertEqual(len(vis_res), 3)
        sent_images = self.server.semantic_image_calls[-1][1]
        self.assertEqual(sent_images[0], raw_jpeg)
        self.assertTrue(sent_images[1].startswith(b"\x89PNG"))
        self.assertTrue(sent_images[2].startswith(b"\x89PNG"))

        # Clearing server models triggers automatic reload and retry
        load_count_before = len(self.server.semantic_load_calls)
        self.server.clear_models()
        res_after = text_emb(["hello"])
        self.assertEqual(res_after[0][0], 5.0)
        self.assertEqual(len(self.server.semantic_load_calls), load_count_before + 1)

    def test_jina_v2_handles_text_vision_and_auto_reload(self):
        model_dir = self._populate_v2_files()
        with patch.object(jina_v2_embedding, "MODEL_CACHE_DIR", self.cache_dir):
            emb = JinaV2Embedding(
                "small", self.requestor, device="CPU", client=self.client
            )

        self.assertEqual(
            snapshot_loaded_devices()[os.path.join(model_dir, "model_quantized.onnx")],
            ("jina_v2", "CUDA"),
        )

        text_out = emb(["front door"], embedding_type="text")
        self.assertEqual(len(text_out), 1)
        self.assertEqual(text_out[0][0], 10.0)

        vis_out = emb([b"rawbytes"], embedding_type="vision")
        self.assertEqual(len(vis_out), 1)
        self.assertEqual(vis_out[0][0], 8.0)

        self.server.clear_models()
        vis_after = emb([b"1234"], embedding_type="vision")
        self.assertEqual(vis_after[0][0], 4.0)
        self.assertEqual(len(self.server.semantic_load_calls), 2)


if __name__ == "__main__":
    unittest.main()
