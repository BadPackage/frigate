"""Handle processing images for face detection and recognition."""

import base64
import datetime
import json
import logging
import mmap
import os
import shutil
from typing import Any

import cv2
import numpy as np

from frigate.comms.embeddings_updater import EmbeddingsRequestEnum
from frigate.comms.event_metadata_updater import (
    EventMetadataPublisher,
    EventMetadataTypeEnum,
)
from frigate.comms.inter_process import InterProcessRequestor
from frigate.config import FrigateConfig
from frigate.const import FACE_DIR
from frigate.data_processing.common.face.detector import FaceDetector
from frigate.data_processing.common.face.recognizer import FaceRecognizer
from frigate.types import TrackedObjectUpdateTypesEnum
from frigate.util.builtin import EventsPerSecond, InferenceSpeed
from frigate.util.file import trim_oldest_files
from frigate.util.image import area, write_image
from frigate.util.path import safe_join, sanitize_path_component

from ..types import DataProcessorMetrics
from .api import RealTimeProcessorApi

logger = logging.getLogger(__name__)


MAX_FACES_ATTEMPTS_AFTER_REC = 6
MAX_FACE_ATTEMPTS = 12


def _extract_yuv_crop_rgb(
    frame: np.ndarray, bbox: tuple[int, int, int, int] | list[int]
) -> np.ndarray:
    """Convert only the requested bounding box of an in-memory I420 frame to RGB."""
    if frame.ndim == 3 and frame.shape[2] == 3:
        h, w = frame.shape[:2]
        x1 = max(0, min(int(bbox[0]), w))
        y1 = max(0, min(int(bbox[1]), h))
        x2 = max(0, min(int(bbox[2]), w))
        y2 = max(0, min(int(bbox[3]), h))
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return np.ascontiguousarray(frame[y1:y2, x1:x2, ::-1])

    frame_h = frame.shape[0] * 2 // 3
    frame_w = frame.shape[1]
    x1 = max(0, min(int(bbox[0]), frame_w))
    y1 = max(0, min(int(bbox[1]), frame_h))
    x2 = max(0, min(int(bbox[2]), frame_w))
    y2 = max(0, min(int(bbox[3]), frame_h))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)

    # Align outward to even coordinates so the sliced I420 sub-planes stay valid.
    ex1 = x1 & ~1
    ey1 = y1 & ~1
    ex2 = min(frame_w, (x2 + 1) & ~1)
    ey2 = min(frame_h, (y2 + 1) & ~1)
    ew = ex2 - ex1
    eh = ey2 - ey1
    if ew < 2 or eh < 2:
        return np.empty((0, 0, 3), dtype=np.uint8)

    flat = frame.ravel()
    y_len = frame_w * frame_h
    uv_w = frame_w // 2
    uv_h = frame_h // 2
    uv_len = uv_w * uv_h

    y_plane = flat[:y_len].reshape((frame_h, frame_w))[ey1:ey2, ex1:ex2]
    u_plane = flat[y_len : y_len + uv_len].reshape((uv_h, uv_w))[
        ey1 // 2 : ey2 // 2, ex1 // 2 : ex2 // 2
    ]
    v_plane = flat[y_len + uv_len : y_len + 2 * uv_len].reshape((uv_h, uv_w))[
        ey1 // 2 : ey2 // 2, ex1 // 2 : ex2 // 2
    ]

    sub_i420 = np.concatenate(
        [y_plane.reshape(-1), u_plane.reshape(-1), v_plane.reshape(-1)]
    ).reshape((eh * 3 // 2, ew))
    rgb = cv2.cvtColor(sub_i420, cv2.COLOR_YUV2RGB_I420)
    dx = x1 - ex1
    dy = y1 - ey1
    return np.ascontiguousarray(rgb[dy : dy + (y2 - y1), dx : dx + (x2 - x1)])


class FaceRealTimeProcessor(RealTimeProcessorApi):
    def __init__(
        self,
        config: FrigateConfig,
        requestor: InterProcessRequestor,
        sub_label_publisher: EventMetadataPublisher,
        metrics: DataProcessorMetrics,
    ):
        super().__init__(config, metrics)
        self.face_config = config.face_recognition
        self.requestor = requestor
        self.sub_label_publisher = sub_label_publisher
        self.requires_face_detection = "face" not in self.config.objects.all_objects
        self.person_face_history: dict[str, list[tuple[str, float, int]]] = {}
        self.camera_current_people: dict[str, list[str]] = {}
        self.faces_per_second = EventsPerSecond()
        self.inference_speed = InferenceSpeed(self.metrics.face_rec_speed)

        self.face_detector = FaceDetector(
            model_size=self.face_config.model_size,
            device=self.face_config.device,
            on_ready=self._on_detector_ready,
        )

        self.label_map: dict[int, str] = {}
        self.recognizer = FaceRecognizer(self.config, self.face_detector)
        self.recognizer.build()

    def _on_detector_ready(self) -> None:
        self.faces_per_second.start()
        if hasattr(self, "recognizer"):
            self.recognizer.build()

    CONFIG_UPDATE_TOPIC = "config/face_recognition"

    def update_config(self, topic: str, payload: Any) -> None:
        """Update face recognition config at runtime."""
        if topic != self.CONFIG_UPDATE_TOPIC:
            return

        previous_min_area = self.config.face_recognition.min_area
        self.config.face_recognition = payload
        self.face_config = payload

        for camera_config in self.config.cameras.values():
            if camera_config.face_recognition.min_area == previous_min_area:
                camera_config.face_recognition.min_area = payload.min_area

        self.recognizer.reconfigure()
        logger.debug("Face recognition config updated dynamically")

    def __update_metrics(self, duration: float) -> None:
        self.faces_per_second.update()
        self.inference_speed.update(duration)

    def process_frame(self, obj_data: dict[str, Any], frame: np.ndarray) -> None:
        """Look for faces in image via zero-copy Rust enrichment RPC."""
        self.metrics.face_rec_fps.value = self.faces_per_second.eps()
        camera = obj_data["camera"]

        if not self.config.cameras[camera].face_recognition.enabled:
            logger.debug("Face recognition disabled for camera %s, skipping", camera)
            return

        start = datetime.datetime.now().timestamp()
        id = obj_data["id"]

        # don't run for non person objects
        if obj_data.get("label") != "person":
            logger.debug("Not processing face for a non person object")
            return

        # don't overwrite sub label for objects that have a sub label
        # that is not a face
        if obj_data.get("sub_label") and id not in self.person_face_history:
            logger.debug(
                "Not processing face due to existing sub label: %s",
                obj_data.get("sub_label"),
            )
            return

        # check if we have hit limits
        if (
            id in self.person_face_history
            and len(self.person_face_history[id]) >= MAX_FACES_ATTEMPTS_AFTER_REC
        ):
            # if we are at max attempts after rec and we have a rec
            if obj_data.get("sub_label"):
                logger.debug(
                    "Not processing due to hitting max attempts after true recognition"
                )
                return

            # if we don't have a rec and are at max attempts
            if len(self.person_face_history[id]) >= MAX_FACE_ATTEMPTS:
                logger.debug("Not processing due to hitting max rec attempts")
                return

        camera_min_area = self.config.cameras[camera].face_recognition.min_area

        if self.requires_face_detection:
            logger.debug("Running manual face detection")
            person_box = obj_data.get("box")

            if not person_box:
                logger.debug("No person box available for %s", id)
                return

            mode = "manual"
            bbox = person_box
        else:
            # don't run for object without attributes
            if not obj_data.get("current_attributes"):
                logger.debug("No attributes to parse")
                return

            face: dict[str, Any] | None = None
            attributes: list[dict[str, Any]] = obj_data.get("current_attributes", [])
            for attr in attributes:
                if attr.get("label") != "face":
                    continue

                if face is None or attr.get("score", 0.0) > face.get("score", 0.0):
                    face = attr

            if not face:
                logger.debug("No face attributes found for %s", id)
                return

            attr_box = face.get("box")

            if not attr_box or area(attr_box) < camera_min_area:
                logger.debug("Invalid face box %s", face)
                return

            mode = "attribute"
            bbox = attr_box

        return_crop = bool(self.config.face_recognition.save_attempts)
        shm_name: str | None = obj_data.get("frame_name")
        frame_time: float | None = obj_data.get("frame_time")
        frame_base: Any = frame.base
        is_shm_backed = shm_name is not None or (
            isinstance(frame_base, (mmap.mmap, memoryview)) and frame_time is not None
        )

        if is_shm_backed:
            frame_w = int(frame.shape[1])
            frame_h = int(frame.shape[0]) * 2 // 3
            rpc_res = self.recognizer.process_shm(
                bbox=bbox,
                width=frame_w,
                height=frame_h,
                mode=mode,
                detection_threshold=self.face_config.detection_threshold,
                min_area=camera_min_area,
                shm_name=shm_name,
                camera=camera,
                frame_time=frame_time,
                return_crop=return_crop,
            )
        else:
            # Non-SHM in-memory frame (for example in unit tests): convert only
            # the requested crop instead of the entire frame.
            crop_rgb = _extract_yuv_crop_rgb(frame, bbox)
            if crop_rgb.size == 0:
                logger.debug("Empty face crop for %s", id)
                return
            rpc_res = self.recognizer.process_shm(
                bbox=bbox,
                width=0,
                height=0,
                mode=mode,
                detection_threshold=self.face_config.detection_threshold,
                min_area=camera_min_area,
                return_crop=return_crop,
                raw_rgb=crop_rgb.tobytes(),
                crop_width=int(crop_rgb.shape[1]),
                crop_height=int(crop_rgb.shape[0]),
            )

        if rpc_res is None:
            logger.debug("Face recognizer is not ready yet for %s", id)
            return

        result, crop_payload = rpc_res
        status = result.get("status")

        if status == "frame_missing":
            logger.debug("Frame no longer available in SHM for %s", id)
            return

        if status == "no_face":
            logger.debug("Detected no faces for person object %s", id)
            return

        if status == "too_small":
            logger.debug(
                "Detected face smaller than min_area %s < %s",
                result.get("face_area"),
                camera_min_area,
            )
            return

        if status == "quality_issue":
            # a face too poor to recognize says nothing about who it is, so it
            # is not counted as an attempt
            logger.debug("Skipping face for %s, it is %s", id, result.get("reason"))
            return

        if status != "ok":
            logger.debug("Face recognizer returned no result for %s (%s)", id, status)
            self.__update_metrics(datetime.datetime.now().timestamp() - start)
            return

        sub_label = str(result["face_name"])
        score = float(result["score"])
        face_area = int(result.get("face_area") or 0)

        if score <= self.face_config.unknown_score:
            sub_label = "unknown"

        logger.debug(
            "Detected best face for person as: %s with probability %s",
            sub_label,
            score,
        )

        if return_crop and crop_payload:
            crop_w = int(result.get("crop_width") or 0)
            crop_h = int(result.get("crop_height") or 0)
            if crop_w > 0 and crop_h > 0 and len(crop_payload) == crop_w * crop_h * 3:
                crop_rgb = np.frombuffer(crop_payload, dtype=np.uint8).reshape(
                    (crop_h, crop_w, 3)
                )
                face_bgr = np.ascontiguousarray(crop_rgb[:, :, ::-1])
                self.write_face_attempt(
                    face_bgr, id, datetime.datetime.now().timestamp(), sub_label, score
                )

        if id not in self.person_face_history:
            self.person_face_history[id] = []

            if camera not in self.camera_current_people:
                self.camera_current_people[camera] = []

            self.camera_current_people[camera].append(id)

        self.person_face_history[id].append((sub_label, score, face_area))
        (weighted_sub_label, weighted_score) = self.weighted_average(
            self.person_face_history[id]
        )

        self.requestor.send_data(
            "tracked_object_update",
            json.dumps(
                {
                    "type": TrackedObjectUpdateTypesEnum.face,
                    "name": weighted_sub_label,
                    "score": weighted_score,
                    "id": id,
                    "camera": camera,
                    "timestamp": start,
                }
            ),
        )

        if weighted_score >= self.face_config.recognition_threshold:
            self.sub_label_publisher.publish(
                (id, weighted_sub_label, weighted_score),
                EventMetadataTypeEnum.sub_label.value,
            )

        self.__update_metrics(datetime.datetime.now().timestamp() - start)

    def handle_request(
        self, topic: str, request_data: dict[str, Any]
    ) -> dict[str, Any] | None:
        if topic == EmbeddingsRequestEnum.clear_face_classifier.value:
            self.recognizer.clear()
            return {"success": True, "message": "Face classifier cleared."}
        elif topic == EmbeddingsRequestEnum.recognize_face.value:
            raw_bytes = base64.b64decode(request_data["image"])
            res = self.recognizer.recognize_image(raw_bytes, threshold=0.5)

            if res is None:
                return {"success": False, "message": "No face was recognized."}

            status = res.get("status")
            if status == "invalid_image":
                return {"message": "Invalid image file.", "success": False}
            if status == "no_face":
                return {"message": "No face was detected.", "success": False}
            if not res.get("found"):
                return {"success": False, "message": "No face was recognized."}

            sub_label = str(res["face_name"])
            score = float(res["score"])

            if score <= self.face_config.unknown_score:
                sub_label = "unknown"

            return {"success": True, "score": score, "face_name": sub_label}
        elif topic == EmbeddingsRequestEnum.register_face.value:
            label = request_data["face_name"]

            if request_data.get("cropped"):
                thumbnail = request_data["image"]
            else:
                raw_bytes = base64.b64decode(request_data["image"])
                det = self.recognizer.detect_crop(raw_bytes, threshold=0.5)

                if det is None or det.get("status") == "no_face":
                    return {
                        "message": "No face was detected.",
                        "success": False,
                    }

                if det.get("status") == "invalid_image":
                    return {"message": "Invalid image file.", "success": False}

                img = cv2.imdecode(
                    np.frombuffer(raw_bytes, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )

                if img is None:
                    return {"message": "Invalid image file.", "success": False}

                face_box = det["bbox"]
                face = img[face_box[1] : face_box[3], face_box[0] : face_box[2]]
                _, thumbnail = cv2.imencode(
                    ".webp", face, [int(cv2.IMWRITE_WEBP_QUALITY), 100]
                )

            # write face to library
            sanitized_label = sanitize_path_component(label)
            folder = safe_join(FACE_DIR, label)

            if sanitized_label is None or folder is None:
                return {
                    "message": f"Invalid face name: {label}",
                    "success": False,
                }

            file = os.path.join(
                folder, f"{sanitized_label}_{datetime.datetime.now().timestamp()}.webp"
            )
            os.makedirs(folder, exist_ok=True)

            # save face image
            with open(file, "wb") as output:
                output.write(thumbnail.tobytes())

            self.recognizer.clear()
            return {
                "message": "Successfully registered face.",
                "success": True,
            }
        elif topic == EmbeddingsRequestEnum.reprocess_face.value:
            current_file: str = request_data["image_file"]
            (id_time, id_rand, timestamp, _, _) = current_file.split("-")
            id = f"{id_time}-{id_rand}"

            if not current_file:
                return {
                    "message": "Invalid image file.",
                    "success": False,
                }

            res = self.recognizer.reprocess_image(current_file, threshold=0.5)

            if res is None:
                return {
                    "message": "Model is still training, please try again in a few moments.",
                    "success": False,
                }

            if res.get("status") == "invalid_image":
                return {
                    "message": "Invalid image file.",
                    "success": False,
                }

            if not res.get("found"):
                return {
                    "message": "Model is still training, please try again in a few moments.",
                    "success": False,
                }

            sub_label = str(res["face_name"])
            score = float(res["score"])

            if score <= self.face_config.unknown_score:
                sub_label = "unknown"

            if "-" in sub_label:
                sub_label = sub_label.replace("-", "_")

            if self.config.face_recognition.save_attempts:
                # write face to library
                folder = os.path.join(FACE_DIR, "train")
                os.makedirs(folder, exist_ok=True)
                new_file = os.path.join(
                    folder, f"{id}-{timestamp}-{sub_label}-{score}.webp"
                )
                shutil.move(current_file, new_file)

            return {
                "message": f"Successfully reprocessed face. Result: {sub_label} (score: {score:.2f})",
                "success": True,
                "face_name": sub_label,
                "score": score,
            }

        return None

    def expire_object(self, object_id: str, camera: str) -> None:
        if object_id in self.person_face_history:
            self.person_face_history.pop(object_id)

            if object_id in self.camera_current_people.get(camera, []):
                self.camera_current_people[camera].remove(object_id)

    def weighted_average(
        self, results_list: list[tuple[str, float, int]], max_weight: int = 4000
    ) -> tuple[str | None, float]:
        """Calculate a robust weighted average, capping area weight and favoring higher scores.

        Args:
            results_list: A list of tuples containing (name, score, face_area).
            max_weight: The maximum weight to apply based on face area.

        Returns:
            A tuple containing the prominent name and its weighted average score,
            or (None, 0.0) if the list is empty.
        """
        if not results_list:
            return None, 0.0

        counts: dict[str, int] = {}
        weighted_scores: dict[str, float] = {}
        total_weights: dict[str, float] = {}

        for name, score, face_area in results_list:
            if name == "unknown":
                continue

            if name not in weighted_scores:
                counts[name] = 0
                weighted_scores[name] = 0.0
                total_weights[name] = 0.0

            # increase count
            counts[name] += 1

            # Capped weight based on face area
            weight: float = min(face_area, max_weight)

            # Score-based weighting (higher scores get more weight)
            weight *= (score - self.face_config.unknown_score) * 10
            weighted_scores[name] += score * weight
            total_weights[name] += weight

        if not weighted_scores:
            return None, 0.0

        best_name = max(weighted_scores, key=lambda k: weighted_scores[k])

        # If the number of faces for this person < min_faces, we are not confident it is a correct result
        if counts[best_name] < self.face_config.min_faces:
            return None, 0.0

        # If the best name has the same number of results as another name, we are not confident it is a correct result
        for name, count in counts.items():
            if name != best_name and counts[best_name] == count:
                return None, 0.0

        weighted_average = weighted_scores[best_name] / total_weights[best_name]

        return best_name, weighted_average

    def write_face_attempt(
        self,
        frame: np.ndarray,
        event_id: str,
        timestamp: float,
        sub_label: str,
        score: float,
    ) -> None:
        if self.config.face_recognition.save_attempts:
            # write face to library
            folder = os.path.join(FACE_DIR, "train")

            if "-" in sub_label:
                sub_label = sub_label.replace("-", "_")

            file = os.path.join(
                folder, f"{event_id}-{timestamp}-{sub_label}-{score}.webp"
            )
            os.makedirs(folder, exist_ok=True)
            write_image(file, frame)
            trim_oldest_files(folder, self.config.face_recognition.save_attempts)
