"""Main-process GenAI maintainer for object/review descriptions, summaries, and provider-backed embeddings/transcription."""

from __future__ import annotations

import base64
import logging
import threading
import time
from multiprocessing.synchronize import Event as MpEvent
from typing import TYPE_CHECKING, Any

from peewee import DoesNotExist

from frigate.comms.config_updater import ConfigSubscriber
from frigate.comms.event_metadata_updater import (
    EventMetadataSubscriber,
    EventMetadataTypeEnum,
)
from frigate.comms.events_updater import EventEndSubscriber, EventUpdateSubscriber
from frigate.comms.inter_process import InterProcessRequestor
from frigate.comms.review_updater import ReviewDataSubscriber
from frigate.config import FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.data_processing.post.object_descriptions import ObjectDescriptionProcessor
from frigate.data_processing.post.review_descriptions import ReviewDescriptionProcessor
from frigate.data_processing.types import DataProcessorMetrics, PostProcessDataEnum
from frigate.embeddings.genai_embedding import GenAIEmbedding
from frigate.events.types import (
    EventStateEnum,
    EventTypeEnum,
    RegenerateDescriptionEnum,
)
from frigate.genai import GenAIClientManager
from frigate.models import Event
from frigate.util.file import get_event_thumbnail_bytes
from frigate.util.image import SharedMemoryFrameManager

if TYPE_CHECKING:
    from frigate.embeddings import EmbeddingsContext

logger = logging.getLogger(__name__)

GENAI_UPDATE_TOPICS = frozenset(
    {
        CameraConfigUpdateEnum.add.name,
        CameraConfigUpdateEnum.objects.name,
        CameraConfigUpdateEnum.object_genai.name,
        CameraConfigUpdateEnum.review.name,
        CameraConfigUpdateEnum.review_genai.name,
    }
)


class _RemoteEmbeddingsAdapter:
    """Adapter passed to ObjectDescriptionProcessor that delegates embedding to Rust."""

    def __init__(self, context: EmbeddingsContext | None) -> None:
        self._context = context

    def embed_description(
        self, event_id: str, description: str, upsert: bool = True
    ) -> Any:
        if self._context is None:
            return None
        if upsert:
            self._context.update_description(event_id, description)
            return None
        return self._context.generate_description_embedding(description)


class GenAiMaintainer:
    """Runs GenAI post-processors and provider callbacks in the main process."""

    def __init__(
        self,
        config: FrigateConfig,
        metrics: DataProcessorMetrics,
        stop_event: MpEvent,
        embeddings_context: EmbeddingsContext | None = None,
    ) -> None:
        self.config = config
        self.metrics = metrics
        self.stop_event = stop_event
        self.embeddings_context = embeddings_context
        self.genai_manager = GenAIClientManager(config)
        self._lock = threading.Lock()

        self.requestor = InterProcessRequestor()
        self.config_updater = CameraConfigUpdateSubscriber(
            self.config,
            self.config.cameras,
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.remove,
                CameraConfigUpdateEnum.objects,
                CameraConfigUpdateEnum.object_genai,
                CameraConfigUpdateEnum.review,
                CameraConfigUpdateEnum.review_genai,
            ],
        )
        self.genai_config_subscriber = ConfigSubscriber("config/genai", exact=True)
        self.event_subscriber = EventUpdateSubscriber()
        self.event_end_subscriber = EventEndSubscriber()
        self.event_metadata_subscriber = EventMetadataSubscriber(
            EventMetadataTypeEnum.regenerate_description
        )
        self.review_subscriber = ReviewDataSubscriber("")
        self.frame_manager = SharedMemoryFrameManager()

        self.object_processor: ObjectDescriptionProcessor | None = None
        self.review_processor: ReviewDescriptionProcessor | None = None
        self._sync_processors()

    def _sync_processors(self) -> None:
        cameras = self.config.cameras.values()
        with self._lock:
            if self.review_processor is None and any(
                c.review.genai.enabled or c.review.genai.enabled_in_config
                for c in cameras
            ):
                logger.debug("Initializing review description processor")
                self.review_processor = ReviewDescriptionProcessor(
                    self.config,
                    self.requestor,
                    self.metrics,
                    self.genai_manager,
                )

            if self.object_processor is None and any(
                c.objects.genai.enabled or c.objects.genai.enabled_in_config
                for c in cameras
            ):
                logger.debug("Initializing object description processor")
                self.object_processor = ObjectDescriptionProcessor(
                    self.config,
                    _RemoteEmbeddingsAdapter(self.embeddings_context),
                    self.requestor,
                    self.metrics,
                    self.genai_manager,
                )

    def handle_genai_embed(self, payload: dict[str, Any]) -> list[list[float]]:
        """Handle `genai_embed` IPC callback from Rust frigate-detector."""
        client = self.genai_manager.embeddings_client
        if client is None:
            raise ValueError("No GenAI embeddings client configured")

        embedding_type = str(payload.get("embedding_type", "text"))
        raw_inputs = payload.get("inputs") or []
        adapter = GenAIEmbedding(client)

        if embedding_type == "vision":
            decoded = [base64.b64decode(item) for item in raw_inputs]
            vectors = adapter(decoded, embedding_type="vision")
        else:
            vectors = adapter([str(item) for item in raw_inputs], embedding_type="text")

        return [vec.tolist() for vec in vectors]

    def handle_genai_transcribe(self, payload: dict[str, Any]) -> str | None:
        """Handle `genai_transcribe` IPC callback from Rust frigate-detector."""
        client = self.genai_manager.transcribe_client
        if client is None:
            return None

        audio_b64 = payload.get("audio_b64")
        if not audio_b64:
            return None
        wav_bytes = base64.b64decode(audio_b64)
        language = payload.get("language")
        return client.transcribe(wav_bytes, language=language)

    def summarize_review(self, start_ts: float, end_ts: float) -> str | None:
        self._sync_processors()
        with self._lock:
            proc = self.review_processor
        if proc is None:
            return None
        return proc.handle_request(
            "summarize_review",
            {"start_ts": start_ts, "end_ts": end_ts},
        )

    def regenerate_review_description(self, review_id: str) -> None:
        self._sync_processors()
        with self._lock:
            proc = self.review_processor
        if proc is None:
            return
        proc.handle_request("regenerate_review_description", {"review_id": review_id})

    def _step(self) -> bool:
        did_work = False

        updated_topics = self.config_updater.check_for_updates()
        if updated_topics:
            did_work = True
            for camera in updated_topics.get("remove", []):
                self.frame_manager.close_camera(camera)
            if updated_topics.keys() & GENAI_UPDATE_TOPICS:
                self._sync_processors()

        while True:
            topic, payload = self.genai_config_subscriber.check_for_update()
            if topic is None:
                break
            did_work = True
            self.config.genai = payload
            self.genai_manager.update_config(self.config)
            with self._lock:
                if self.object_processor is not None:
                    self.object_processor.update_config(topic, payload)
                if self.review_processor is not None:
                    self.review_processor.update_config(topic, payload)

        with self._lock:
            obj_proc = self.object_processor
            rev_proc = self.review_processor

        # Event updates (only needed when object_processor is active)
        update = self.event_subscriber.check_for_update()
        if update is not None:
            did_work = True
            if obj_proc is not None:
                source_type, event_type, camera, frame_name, data, frame_time = update
                if (
                    camera
                    and source_type == EventTypeEnum.tracked_object
                    and event_type != EventStateEnum.end
                ):
                    camera_config = self.config.cameras.get(camera)
                    if (
                        camera_config is not None
                        and camera_config.objects.genai.enabled
                    ):
                        yuv_frame = self.frame_manager.get(
                            frame_name, camera_config.frame_shape_yuv, frame_time
                        )
                        if yuv_frame is not None:
                            obj_proc.process_data(
                                {
                                    "camera": camera,
                                    "data": data,
                                    "state": "update",
                                    "yuv_frame": yuv_frame,
                                },
                                PostProcessDataEnum.tracked_object,
                            )

        # Finalized events
        while True:
            ended = self.event_end_subscriber.check_for_update()
            if ended is None:
                break
            did_work = True
            if obj_proc is None:
                continue
            event_id, camera, updated_db = ended
            if not updated_db or camera not in self.config.cameras:
                obj_proc.cleanup_event(event_id)
                continue
            try:
                event: Event = Event.get(Event.id == event_id)
            except DoesNotExist:
                obj_proc.cleanup_event(event_id)
                continue
            if event.data.get("type") != "object":
                obj_proc.cleanup_event(event_id)
                continue
            thumbnail = get_event_thumbnail_bytes(event)
            obj_proc.process_data(
                {
                    "event": event,
                    "camera": camera,
                    "state": "finalize",
                    "thumbnail": thumbnail,
                },
                PostProcessDataEnum.tracked_object,
            )

        # Review updates
        while True:
            review_updates = self.review_subscriber.check_for_update()
            if review_updates is None:
                break
            did_work = True
            if rev_proc is not None:
                rev_proc.process_data(review_updates, PostProcessDataEnum.review)

        # Regenerate object description requests
        topic, payload = self.event_metadata_subscriber.check_for_update()
        if topic is not None:
            did_work = True
            if obj_proc is not None and payload:
                event_id, source, force = payload
                if event_id:
                    obj_proc.handle_request(
                        "regenerate_description",
                        {
                            "event_id": event_id,
                            "source": RegenerateDescriptionEnum(source),
                            "force": force,
                        },
                    )

        return did_work

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                if not self._step():
                    time.sleep(0.01)
        finally:
            self.config_updater.stop()
            self.genai_config_subscriber.stop()
            self.event_subscriber.stop()
            self.event_end_subscriber.stop()
            self.event_metadata_subscriber.stop()
            self.review_subscriber.stop()
            self.requestor.stop()
