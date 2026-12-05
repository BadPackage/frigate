import unittest
from unittest.mock import MagicMock

import numpy as np
import zmq

import frigate.object_detection.base


class TestRemoteObjectDetector(unittest.TestCase):
    """Cover the label lookup that turns raw class ids into detections."""

    def _build_detector(self, labels, rows):
        detector = frigate.object_detection.base.RemoteObjectDetector.__new__(
            frigate.object_detection.base.RemoteObjectDetector
        )
        detector.labels = labels
        detector.name = "front_door"
        detector.fps = MagicMock()
        detector.stop_event = MagicMock()
        detector.stop_event.is_set.return_value = False
        detector.unnamed_class_ids = set()
        detector.np_shm = np.zeros((1, 320, 320, 3), np.uint8)
        reply = np.array(rows, "<f4").tobytes()
        detector._request = MagicMock(return_value=reply)
        return detector

    def test_maps_class_ids_to_labels(self):
        rows = [[2, 0.9, 0.1, 0.2, 0.3, 0.4], [0, 0.8, 0.5, 0.6, 0.7, 0.8]] + [
            [0, 0, 0, 0, 0, 0]
        ] * 18
        detector = self._build_detector({0: "person", 2: "car"}, rows)

        results = detector.detect(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertEqual([r[0] for r in results], ["car", "person"])

    def test_skips_class_ids_the_labelmap_does_not_name(self):
        # a labelmap that names fewer classes than the model emits
        rows = [[7, 0.9, 0.1, 0.2, 0.3, 0.4], [0, 0.8, 0.5, 0.6, 0.7, 0.8]] + [
            [0, 0, 0, 0, 0, 0]
        ] * 18
        detector = self._build_detector({0: "person"}, rows)

        results = detector.detect(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertEqual([r[0] for r in results], ["person"])
        self.assertEqual(detector.unnamed_class_ids, {7})

    def test_warns_once_per_unnamed_class_id(self):
        rows = [
            [7, 0.9, 0.1, 0.2, 0.3, 0.4],
            [7, 0.8, 0.1, 0.2, 0.3, 0.4],
            [9, 0.7, 0.1, 0.2, 0.3, 0.4],
        ] + [[0, 0, 0, 0, 0, 0]] * 17
        detector = self._build_detector({0: "person"}, rows)

        with self.assertLogs("frigate.object_detection.base", level="WARNING") as logs:
            detector.detect(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertEqual(len(logs.output), 2)
        self.assertEqual(detector.unnamed_class_ids, {7, 9})

    def test_empty_labelmap_drops_detections_instead_of_raising(self):
        rows = [[0, 0.9, 0.1, 0.2, 0.3, 0.4]] + [[0, 0, 0, 0, 0, 0]] * 19
        detector = self._build_detector({}, rows)

        results = detector.detect(np.zeros((1, 320, 320, 3), np.uint8))

        self.assertEqual(results, [])

    def test_failed_request_returns_no_detections(self):
        rows = [[0, 0.9, 0.1, 0.2, 0.3, 0.4]] + [[0, 0, 0, 0, 0, 0]] * 19
        detector = self._build_detector({0: "person"}, rows)
        detector._request.return_value = None

        self.assertEqual(detector.detect(np.zeros((1, 320, 320, 3), np.uint8)), [])

    def test_short_reply_returns_no_detections(self):
        detector = self._build_detector({0: "person"}, [[0, 0.9, 0, 0, 1, 1]])

        self.assertEqual(detector.detect(np.zeros((1, 320, 320, 3), np.uint8)), [])

    def test_request_error_returns_no_detections(self):
        rows = [[0, 0.9, 0.1, 0.2, 0.3, 0.4]] + [[0, 0, 0, 0, 0, 0]] * 19
        detector = self._build_detector({0: "person"}, rows)
        detector._request.side_effect = zmq.ZMQError()

        self.assertEqual(detector.detect(np.zeros((1, 320, 320, 3), np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
