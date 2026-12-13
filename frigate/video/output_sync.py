"""Keep the stream server's outputs on the current config."""

import logging
from multiprocessing.synchronize import Event as MpEvent

from frigate.comms.config_updater import ConfigSubscriber
from frigate.config import BirdseyeConfig, FrigateConfig
from frigate.config.camera.updater import (
    CameraConfigUpdateEnum,
    CameraConfigUpdateSubscriber,
)
from frigate.video.stream_server import StreamServer, output_server_config

logger = logging.getLogger(__name__)

SYNC_INTERVAL_S = 1.0


class OutputConfigSync:
    """Send the session the config of its outputs whenever it changes.

    JSMpeg, previews and Birdseye run in the stream server, which can't hear
    Frigate's config updates. This applies the updates they depend on
    (cameras added and removed, enabled, recording, live and Birdseye
    settings) and sends the outputs' config when the result differs.
    """

    def __init__(
        self, config: FrigateConfig, stop_event: MpEvent, stream_server: StreamServer
    ) -> None:
        self.config = config
        self.stop_event = stop_event
        self.stream_server = stream_server
        self.config_subscriber = CameraConfigUpdateSubscriber(
            self.config,
            self.config.cameras,
            [
                CameraConfigUpdateEnum.add,
                CameraConfigUpdateEnum.birdseye,
                CameraConfigUpdateEnum.enabled,
                CameraConfigUpdateEnum.live,
                CameraConfigUpdateEnum.record,
                CameraConfigUpdateEnum.remove,
            ],
        )
        self.birdseye_subscriber = ConfigSubscriber("config/birdseye", exact=True)

    def sync(self) -> None:
        """Apply pending updates and send the outputs' config if it changed."""
        self.config_subscriber.check_for_updates()

        while True:
            topic, birdseye = self.birdseye_subscriber.check_for_update()

            if topic is None:
                break

            # only the global fields arrive here; per camera settings come
            # on config/cameras/<name>/birdseye
            if isinstance(birdseye, BirdseyeConfig):
                self.config.birdseye = birdseye

        self.stream_server.set_output(output_server_config(self.config))

    def run(self) -> None:
        try:
            while not self.stop_event.wait(SYNC_INTERVAL_S):
                self.sync()
        finally:
            self.config_subscriber.stop()
            self.birdseye_subscriber.stop()
