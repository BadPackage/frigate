"""Tests for the Jina tokenizer loading and image preprocessing."""

import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers, processors

from frigate.embeddings.onnx.base_embedding import (
    TOKENIZER_FILE,
    load_tokenizer,
    migrate_legacy_tokenizer,
)
from frigate.embeddings.onnx.jina_v1_embedding import JinaV1ImageEmbedding

PAD_ID = 7

PREPROCESSOR_CONFIG = {
    "interpolation": "bicubic",
    "mean": [0.48145466, 0.4578275, 0.40821073],
    "resize_mode": "shortest",
    "size": 224,
    "std": [0.26862954, 0.26130258, 0.27577711],
}


def _save_tokenizer(path: str) -> None:
    """Save a small tokenizer.json with truncation and padding baked in."""
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3, "b": 4, "c": 5}
    vocab["[PAD]"] = PAD_ID
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    tokenizer.enable_truncation(3)
    tokenizer.enable_padding(length=10, pad_id=PAD_ID, pad_token="[PAD]")
    tokenizer.save(path)


class TestLoadTokenizer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.path = os.path.join(self.dir, TOKENIZER_FILE)
        _save_tokenizer(self.path)

    def test_ignores_saved_truncation_and_padding(self):
        tokenizer = load_tokenizer(self.path)
        self.assertEqual(tokenizer.encode("a b c a b").ids, [1, 3, 4, 5, 3, 4, 2])
        self.assertEqual(tokenizer.encode("").ids, [1, 2])

    def test_pad_to_longest_uses_the_file_pad_token(self):
        tokenizer = load_tokenizer(self.path, pad_to_longest=True)
        short, long = tokenizer.encode_batch(["a", "a b c"])
        self.assertEqual(short.ids, [1, 3, 2, PAD_ID, PAD_ID])
        self.assertEqual(short.attention_mask, [1, 1, 1, 0, 0])
        self.assertEqual(short.type_ids, [0, 0, 0, 0, 0])
        self.assertEqual(long.ids, [1, 3, 4, 5, 2])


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
        with open(self.legacy_file) as f:
            saved = f.read()

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        with open(self.target) as f:
            self.assertEqual(f.read(), saved)

    def test_unreadable_saved_tokenizer_is_dropped(self):
        with open(self.legacy_file, "w") as f:
            f.write('{"version": "1.0", "trunc')

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        self.assertFalse(os.path.exists(self.target))

    def test_keeps_an_existing_tokenizer(self):
        _save_tokenizer(self.legacy_file)
        with open(self.target, "w") as f:
            f.write("current")

        migrate_legacy_tokenizer(self.dir)

        self.assertFalse(os.path.exists(self.legacy_dir))
        with open(self.target) as f:
            self.assertEqual(f.read(), "current")

    def test_nothing_to_migrate(self):
        shutil.rmtree(self.legacy_dir)
        migrate_legacy_tokenizer(self.dir)
        self.assertEqual(os.listdir(self.dir), [])


class TestJinaV1ImagePreprocessing(unittest.TestCase):
    def setUp(self):
        self.embedding = JinaV1ImageEmbedding.__new__(JinaV1ImageEmbedding)
        self.embedding.preprocessor_config = PREPROCESSOR_CONFIG

    def _expected(self, rgb: tuple[int, int, int]) -> np.ndarray:
        mean = np.array(PREPROCESSOR_CONFIG["mean"], dtype=np.float32)
        std = np.array(PREPROCESSOR_CONFIG["std"], dtype=np.float32)
        return (np.array(rgb, dtype=np.float32) / 255 - mean) / std

    def test_output_is_a_square_crop_of_the_config_size(self):
        for size in [(640, 480), (480, 640), (224, 224), (100, 50), (3, 900)]:
            image = Image.new("RGB", size, (10, 20, 30))
            pixels = self.embedding._preprocess_image(image)
            self.assertEqual(pixels.shape, (1, 3, 224, 224), size)
            self.assertEqual(pixels.dtype, np.float32)

    def test_normalizes_with_config_mean_and_std(self):
        pixels = self.embedding._preprocess_image(Image.new("RGB", (300, 200), "red"))
        np.testing.assert_allclose(
            pixels[0, :, 100, 100], self._expected((255, 0, 0)), rtol=1e-6
        )

    def test_crops_the_center(self):
        # a 448x224 image with a black left half and a white right half keeps
        # the 112 columns either side of the middle
        image = Image.new("RGB", (448, 224), "black")
        image.paste((255, 255, 255), (224, 0, 448, 224))
        pixels = self.embedding._preprocess_image(image)
        np.testing.assert_allclose(pixels[0, :, 0, 0], self._expected((0, 0, 0)))
        np.testing.assert_allclose(
            pixels[0, :, 0, 223], self._expected((255, 255, 255)), rtol=1e-6
        )

    def test_transparent_pixels_become_white(self):
        image = Image.new("RGBA", (224, 224), (0, 0, 0, 0))
        pixels = self.embedding._preprocess_image(image)
        np.testing.assert_allclose(
            pixels[0, :, 50, 50], self._expected((255, 255, 255)), rtol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
