"""Tests for SCRFD face detection, face alignment, quality checks, matching, and Rust RPC."""

import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from frigate.data_processing.common.face import detector as detector_module
from frigate.data_processing.common.face.detector import (
    FACE_TEMPLATE,
    FACE_TEMPLATE_SIZE,
    SCRFD_INPUT_SIZE,
    SCRFD_STRIDES,
    DetectionResult,
    FaceDetector,
)
from frigate.data_processing.common.face.recognizer import (
    MAX_YAW,
    MIN_MARGIN,
    FaceRecognizer,
    build_class_mean,
    edge_balance,
    similarity_to_confidence,
    yaw,
)
from frigate.detectors.detection_runners import (
    clear_loaded_devices,
    snapshot_loaded_devices,
)
from frigate.detectors.enrichment_client import EnrichmentClient
from frigate.embeddings.types import EnrichmentModelTypeEnum
from frigate.test.test_enrichment_client import MockEnrichmentServer

TEMPLATE_LANDMARKS = tuple((float(x), float(y)) for x, y in FACE_TEMPLATE)


def _scrfd_outputs(faces: list[tuple[int, int, float]]) -> list[np.ndarray]:
    """SCRFD outputs with a 40px face centered on each (x, y) at stride 8.

    Every face has a box reaching 20px from its anchor on all sides and
    landmarks at the template positions relative to the box.
    """
    outputs = []
    sizes = {s: (SCRFD_INPUT_SIZE // s) ** 2 * 2 for s in SCRFD_STRIDES}

    for stride in SCRFD_STRIDES:
        outputs.append(np.zeros((sizes[stride], 1), np.float32))
    for stride in SCRFD_STRIDES:
        outputs.append(np.zeros((sizes[stride], 4), np.float32))
    for stride in SCRFD_STRIDES:
        outputs.append(np.zeros((sizes[stride], 10), np.float32))

    columns = SCRFD_INPUT_SIZE // 8
    for x, y, score in faces:
        index = ((y // 8) * columns + x // 8) * 2
        outputs[0][index] = score
        outputs[3][index] = np.full(4, 20 / 8)
        # template landmarks scaled from 112px onto the 40px box
        offsets = FACE_TEMPLATE * (40 / FACE_TEMPLATE_SIZE) - 20
        outputs[6][index] = (offsets / 8).reshape(-1)

    return outputs


def _detector(outputs: list[np.ndarray]) -> FaceDetector:
    """A detector with a stubbed model, bypassing downloads."""
    detector = FaceDetector.__new__(FaceDetector)
    detector.lock = threading.Lock()
    detector.runner = MagicMock()
    detector.runner.run.return_value = outputs
    detector.input_name = "input.1"
    detector._ready = True
    return detector


class TestScrfdDecoding(unittest.TestCase):
    def test_face_is_scaled_back_to_the_image(self):
        # a 1280px wide image is halved to fit the 640px input
        detector = _detector(_scrfd_outputs([(200, 120, 0.9)]))

        result = detector.detect(np.zeros((960, 1280, 3), np.uint8), 0.5)

        assert result is not None
        self.assertEqual(result.face, (360, 200, 440, 280))
        self.assertAlmostEqual(result.landmarks[2][0], 400, delta=1)
        self.assertAlmostEqual(result.score, 0.9, places=5)

    def test_faces_below_the_threshold_are_dropped(self):
        detector = _detector(_scrfd_outputs([(200, 120, 0.4)]))

        self.assertIsNone(detector.detect(np.zeros((640, 640, 3), np.uint8), 0.5))

    def test_largest_face_is_returned(self):
        outputs = _scrfd_outputs([(100, 100, 0.95), (400, 400, 0.8)])
        # widen the second face to 80px
        index = ((400 // 8) * (SCRFD_INPUT_SIZE // 8) + 400 // 8) * 2
        outputs[3][index] = np.full(4, 40 / 8)
        detector = _detector(outputs)

        result = detector.detect(np.zeros((640, 640, 3), np.uint8), 0.5)

        assert result is not None
        self.assertEqual(result.face, (360, 360, 440, 440))

    def test_overlapping_duplicates_are_suppressed(self):
        detector = _detector(_scrfd_outputs([(200, 200, 0.9), (208, 200, 0.8)]))

        faces = detector.detect_all(np.zeros((640, 640, 3), np.uint8), 0.5)

        self.assertEqual(len(faces), 1)
        self.assertAlmostEqual(faces[0].score, 0.9, places=5)

    def test_face_cut_off_at_the_edge_stays_inside_the_image(self):
        detector = _detector(_scrfd_outputs([(0, 0, 0.9)]))

        result = detector.detect(np.zeros((640, 640, 3), np.uint8), 0.5)

        assert result is not None
        self.assertEqual(result.face[:2], (0, 0))
        # landmarks stay unclamped for the alignment fit
        self.assertLess(result.landmarks[0][0], 0)

    def test_crop_landmarks_come_back_in_crop_coordinates(self):
        detector = _detector([])
        crop = np.zeros((100, 80, 3), np.uint8)
        padded_face = DetectionResult(
            face=(50, 60, 120, 150), landmarks=((60.0, 70.0),) * 5, score=0.8
        )

        with patch.object(detector, "detect", return_value=padded_face) as detect:
            result = detector.detect_in_crop(crop)

        # padded by half of the crop on every side
        self.assertEqual(detect.call_args.args[0].shape, (200, 160, 3))
        assert result is not None
        self.assertEqual(result.face, (10, 10, 80, 100))
        self.assertEqual(result.landmarks[0], (20.0, 20.0))


class TestLegacyModels(unittest.TestCase):
    def test_replaced_models_are_removed_from_the_cache(self):
        with tempfile.TemporaryDirectory() as cache:
            for name in ("facedet.onnx", "landmarkdet.yaml", "facenet.tflite"):
                open(os.path.join(cache, name), "w").close()
            open(os.path.join(cache, "scrfd_10g.onnx"), "w").close()

            with patch.object(detector_module, "FACE_DET_DIR", cache):
                det = FaceDetector(model_size="large")

            self.assertTrue(det.is_ready)
            self.assertEqual(os.listdir(cache), ["scrfd_10g.onnx"])


def _recognizer(blur_filter: bool = True) -> FaceRecognizer:
    """A recognizer with stubbed models."""
    recognizer = FaceRecognizer.__new__(FaceRecognizer)
    recognizer.config = MagicMock()
    recognizer.config.face_recognition.blur_confidence_filter = blur_filter
    recognizer.config.face_recognition.unknown_score = 0.8
    recognizer.detector = MagicMock()
    recognizer.detector.is_ready = True
    recognizer.face_embedder = MagicMock()
    recognizer.mean_embs = {}
    recognizer._client = None
    recognizer._config_lock = threading.Lock()
    recognizer._configured = False
    recognizer._config_generation = 0
    return recognizer


class TestAlignFace(unittest.TestCase):
    def _assert_lands_on_template(self, output_size: int):
        # place the landmarks as a scaled and shifted copy of the template, so
        # a correct warp puts them back onto the template exactly
        source = tuple(map(tuple, FACE_TEMPLATE * 2.0 + np.array([60.0, 25.0])))

        image = np.zeros((300, 300, 3), np.uint8)
        for x, y in source:
            cv2.circle(image, (int(round(x)), int(round(y))), 4, (255, 255, 255), -1)

        aligned = FaceRecognizer.align_face(image, source, output_size)

        assert aligned is not None
        self.assertEqual(aligned.shape, (output_size, output_size, 3))

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        for x, y in FACE_TEMPLATE * (output_size / FACE_TEMPLATE_SIZE):
            window = gray[int(y) - 2 : int(y) + 3, int(x) - 2 : int(x) + 3]
            self.assertGreater(
                window.max(),
                200,
                f"no landmark near ({x:.0f}, {y:.0f}) at {output_size}",
            )

    def test_landmarks_are_warped_onto_the_template(self):
        self._assert_lands_on_template(FACE_TEMPLATE_SIZE)

    def test_template_is_scaled_to_the_model_input_size(self):
        self._assert_lands_on_template(160)

    def test_face_without_landmarks_is_detected_in_the_crop(self):
        recognizer = _recognizer()
        recognizer.detector.detect_in_crop.return_value = None

        self.assertIsNone(recognizer.embed(np.zeros((60, 60, 3), np.uint8)))
        recognizer.detector.detect_in_crop.assert_called_once()


class TestQuality(unittest.TestCase):
    def test_frontal_face_has_no_yaw(self):
        self.assertAlmostEqual(yaw(TEMPLATE_LANDMARKS), 0, delta=0.02)

    def test_turned_face_is_skipped(self):
        left_eye, right_eye, nose, *mouth = TEMPLATE_LANDMARKS
        # nose in line with the right eye
        turned = (left_eye, right_eye, (right_eye[0], nose[1]), *mouth)
        self.assertGreater(yaw(turned), MAX_YAW)

        issue = _recognizer().quality_issue(np.zeros((112, 112, 3)), turned)

        assert issue is not None
        self.assertIn("turned away", issue)

    def test_flat_face_is_too_blurry(self):
        flat = np.full((112, 112, 3), 128, np.uint8)

        issue = _recognizer().quality_issue(flat, TEMPLATE_LANDMARKS)

        assert issue is not None
        self.assertIn("blurry", issue)

    def test_detailed_face_passes(self):
        rng = np.random.default_rng(0)
        detailed = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)

        self.assertGreater(edge_balance(detailed), 0.8)
        self.assertIsNone(_recognizer().quality_issue(detailed, TEMPLATE_LANDMARKS))

    def test_motion_blurred_face_is_too_blurry(self):
        rng = np.random.default_rng(0)
        detailed = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
        kernel = np.zeros((15, 15), np.float32)
        kernel[7, :] = 1 / 15
        smeared = cv2.filter2D(detailed, -1, kernel)

        issue = _recognizer().quality_issue(smeared, TEMPLATE_LANDMARKS)

        assert issue is not None
        self.assertIn("blurry", issue)

    def test_soft_face_is_still_usable(self):
        # evenly soft detail, as from focus or distance, keeps its balance
        rng = np.random.default_rng(0)
        detailed = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
        soft = cv2.GaussianBlur(detailed, (0, 0), 2.0)

        self.assertIsNone(_recognizer().quality_issue(soft, TEMPLATE_LANDMARKS))

    def test_blur_check_follows_the_filter_setting(self):
        flat = np.full((112, 112, 3), 128, np.uint8)

        self.assertIsNone(
            _recognizer(blur_filter=False).quality_issue(flat, TEMPLATE_LANDMARKS)
        )


class TestBuildClassMean(unittest.TestCase):
    def test_drops_corrupted_outlier_vectors_without_scipy(self):
        good = [
            np.array([1.0, (i - 3.5) * 0.02, 0.01], dtype=np.float32) for i in range(8)
        ]
        good = [v / np.linalg.norm(v) for v in good]
        outliers = [
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
            np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        ]
        mean = build_class_mean(good + outliers)
        unit = mean / np.linalg.norm(mean)
        self.assertGreater(float(unit[0]), 0.995)


class TestMatching(unittest.TestCase):
    def _classify(self, means: dict[str, list[float]], embedding: list[float]):
        recognizer = _recognizer()
        recognizer.mean_embs = {
            name: np.array(mean) / np.linalg.norm(mean) for name, mean in means.items()
        }
        recognizer.face_embedder.return_value = [np.array(embedding, np.float32)]
        return recognizer.classify(
            np.zeros((112, 112, 3), np.uint8), TEMPLATE_LANDMARKS
        )

    def test_closest_person_is_returned(self):
        result = self._classify({"tom": [1, 0, 0], "sam": [0, 1, 0]}, [0.9, 0.1, 0.4])

        assert result is not None
        name, score = result
        self.assertEqual(name, "tom")
        expected = similarity_to_confidence(0.9 / np.linalg.norm([0.9, 0.1, 0.4]))
        self.assertAlmostEqual(score, expected, places=2)

    def test_guess_between_two_people_is_unknown(self):
        # equally close to both, well within the margin
        result = self._classify({"tom": [1, 0, 0], "sam": [0, 1, 0]}, [1, 1, 0.2])

        assert result is not None
        self.assertLessEqual(result[1], 0.8)
        self.assertGreater(MIN_MARGIN, 0)

    def test_single_person_is_not_held_to_a_margin(self):
        result = self._classify({"tom": [1, 0, 0]}, [1, 0.05, 0])

        assert result is not None
        self.assertGreater(result[1], 0.99)


class TestFaceRecognizerRpc(unittest.TestCase):
    def setUp(self):
        clear_loaded_devices()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.socket_path = os.path.join(self.tmp.name, "enrichment.sock")
        self.server = MockEnrichmentServer(self.socket_path, device="CUDA")
        self.addCleanup(self.server.stop)
        self.client = EnrichmentClient(self.socket_path, connect_timeout=3.0)
        self.addCleanup(self.client.close)

        self.det_path = os.path.join(self.tmp.name, "scrfd_10g.onnx")
        self.emb_path = os.path.join(self.tmp.name, "arcface.onnx")
        open(self.det_path, "wb").close()
        open(self.emb_path, "wb").close()

    def test_configure_rpc_calls_device_recording_and_auto_reconfigure(self):
        recognizer = _recognizer()
        recognizer._client = self.client
        recognizer.detector.model_path = self.det_path
        recognizer.detector.device = "GPU"
        recognizer.face_embedder.is_ready = True
        recognizer.face_embedder.model_path = self.emb_path
        recognizer.face_embedder.device = "GPU"
        recognizer.face_embedder.model_type = EnrichmentModelTypeEnum.arcface

        res = recognizer.process_shm(
            bbox=(10, 20, 110, 220),
            width=1280,
            height=720,
            shm_name="cam_frame0",
            camera="cam",
            frame_time=100.5,
            return_crop=True,
        )
        assert res is not None
        header, crop = res
        self.assertEqual(header["status"], "ok")
        self.assertEqual(header["face_name"], "alice")
        self.assertEqual(len(crop), 48)

        devices = snapshot_loaded_devices()
        self.assertEqual(devices[self.det_path], ("scrfd", "CUDA"))
        self.assertEqual(devices[self.emb_path], ("arcface", "CUDA"))

        rec = recognizer.recognize_image(b"img", threshold=0.5)
        assert rec is not None
        self.assertTrue(rec["found"])

        det = recognizer.detect_crop(b"img", threshold=0.5)
        assert det is not None
        self.assertEqual(det["bbox"], [10, 20, 90, 100])

        reproc = recognizer.reprocess_image("/faces/train/img.webp", threshold=0.5)
        assert reproc is not None
        self.assertEqual(reproc["face_name"], "bob")

        recognizer.clear()
        self.assertEqual(self.server.face_clear_calls, 1)

        # Simulate frigate-detector restart clearing face config -> auto reconfigures
        self.server.clear_models()
        rec2 = recognizer.recognize_image(b"img", threshold=0.5)
        assert rec2 is not None
        self.assertTrue(rec2["found"])
        self.assertEqual(len(self.server.face_configure_calls), 2)


if __name__ == "__main__":
    unittest.main()
