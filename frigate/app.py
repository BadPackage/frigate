import datetime
import logging
import multiprocessing as mp
import os
import secrets
import shutil
import sys
from multiprocessing import Queue
from multiprocessing.managers import DictProxy, SyncManager
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

import uvicorn
from peewee import SqliteDatabase
from peewee_migrate import Router

from frigate.api.auth import hash_password
from frigate.api.fastapi_app import create_fastapi_app
from frigate.camera import CameraMetrics, PTZMetrics
from frigate.camera.maintainer import CameraMaintainer
from frigate.comms.base_communicator import Communicator
from frigate.comms.core_client import (
    CoreCommsClient,
    CoreStatsProxy,
    CoreStorageProxy,
)
from frigate.comms.dispatcher import Dispatcher
from frigate.comms.event_metadata_updater import EventMetadataPublisher
from frigate.comms.inter_process import SOCKET_REP_REQ as COMMS_SOCKET_ENDPOINT
from frigate.comms.inter_process import InterProcessCommunicator
from frigate.comms.mqtt import MqttClient
from frigate.comms.webpush import WebPushClient
from frigate.comms.ws import WebSocketClient
from frigate.comms.zmq_proxy import SOCKET_PUB as ZMQ_PROXY_PUB
from frigate.comms.zmq_proxy import SOCKET_SUB as ZMQ_PROXY_SUB
from frigate.comms.zmq_proxy import ZmqProxy
from frigate.config.camera.updater import CameraConfigUpdatePublisher
from frigate.config.config import FrigateConfig
from frigate.config.holder import ConfigHolder
from frigate.config.profile_manager import ProfileManager
from frigate.const import (
    CACHE_DIR,
    CLIPS_DIR,
    CONFIG_DIR,
    EXPORT_DIR,
    FACE_DIR,
    MODEL_CACHE_DIR,
    RECORD_DIR,
    THUMB_DIR,
    TRIGGER_DIR,
)
from frigate.data_processing.types import DataProcessorMetrics
from frigate.db.sqlitevecq import SqliteVecQueueDatabase
from frigate.debug_replay import (
    DebugReplayManager,
    cleanup_replay_cameras,
)
from frigate.embeddings import EmbeddingsContext
from frigate.embeddings.config_sync import (
    EmbeddingsConfigSync,
    embeddings_server_config,
)
from frigate.embeddings.genai_maintainer import GenAiMaintainer
from frigate.events.cleanup import EventCleanup
from frigate.events.maintainer import EventProcessor
from frigate.jobs.export import reap_stale_exports
from frigate.jobs.motion_search import stop_all_motion_search_jobs
from frigate.log import _stop_logging
from frigate.models import (
    Event,
    Export,
    Notice,
    NoticeStats,
    Previews,
    Recordings,
    RecordingsToDelete,
    Regions,
    ReviewSegment,
    Timeline,
    Trigger,
    User,
)
from frigate.notices import install_registry
from frigate.notices.registry import NoticeRegistry
from frigate.object_detection.base import (
    SHM_DIR,
    InferenceServer,
    ObjectDetectProcess,
    detector_runners,
)
from frigate.ptz.autotrack import PtzAutoTracker
from frigate.ptz.onvif import OnvifController
from frigate.record.cleanup import RecordingCleanup
from frigate.record.export import migrate_exports
from frigate.record.maintainer import RecordingMaintainer
from frigate.review.maintainer import ReviewSegmentMaintainer
from frigate.stats.emitter import StatsEmitter
from frigate.stats.util import stats_init
from frigate.storage import StorageMaintainer
from frigate.timeline import TimelineProcessor
from frigate.track.object_processing import DetectedFramesProxy
from frigate.util.builtin import empty_and_close_queue
from frigate.util.ownership import chown_to_runtime, find_unwritable_database_path
from frigate.util.services import set_file_limit
from frigate.util.thread_guard import ThreadGuard
from frigate.version import VERSION
from frigate.video.output_sync import OutputConfigSync
from frigate.video.stream_server import StreamServer
from frigate.watchdog import FrigateWatchdog

logger = logging.getLogger(__name__)


class FrigateApp:
    def __init__(
        self, config: FrigateConfig, manager: SyncManager, stop_event: MpEvent
    ) -> None:
        self.metrics_manager = manager
        self.stop_event = stop_event
        # Kept open until stream_server.stop() finishes closing active segments,
        # so the recording maintainer flushes them out of cache before exiting.
        self.recording_stop_event: MpEvent = mp.Event()
        self.inference_server: InferenceServer | None = None
        self.detectors: dict[str, ObjectDetectProcess] = {}
        self.log_queue: Queue = mp.Queue()
        self.camera_metrics: DictProxy = self.metrics_manager.dict()

        self.embeddings_metrics = DataProcessorMetrics(self.metrics_manager)
        self.ptz_metrics: dict[str, PTZMetrics] = {}
        self.processes: dict[str, int] = {}
        self.embeddings: EmbeddingsContext | None = None
        self.config_holder = ConfigHolder(config)

    @property
    def config(self) -> FrigateConfig:
        """The current config, not the one Frigate booted with.

        Read through the holder so the deferred watchdog factories below build
        a replacement process from the config as it is now. There is no setter
        on purpose: a plain attribute would let a caller pin this back to a
        single object and reintroduce the staleness.
        """
        return self.config_holder.config

    def ensure_dirs(self) -> None:
        dirs = [
            CONFIG_DIR,
            RECORD_DIR,
            THUMB_DIR,
            f"{CLIPS_DIR}/cache",
            CACHE_DIR,
            MODEL_CACHE_DIR,
            EXPORT_DIR,
        ]

        if self.config.face_recognition.enabled:
            dirs.append(FACE_DIR)

        if self.config.semantic_search.enabled:
            dirs.append(TRIGGER_DIR)

        for d in dirs:
            if not os.path.exists(d) and not os.path.islink(d):
                logger.info(f"Creating directory: {d}")
                os.makedirs(d, exist_ok=True)
                chown_to_runtime(d)
            else:
                logger.debug(f"Skipping directory: {d}")

    def init_debug_replay_manager(self) -> None:
        self.replay_manager = DebugReplayManager()

    def init_camera_metrics(self) -> None:
        # create camera_metrics
        for camera_name in self.config.cameras.keys():
            self.camera_metrics[camera_name] = CameraMetrics(self.metrics_manager)
            self.ptz_metrics[camera_name] = PTZMetrics(camera_name)

    def init_queues(self) -> None:
        # Queue for timeline events
        self.timeline_queue: Queue = mp.Queue()

    def init_database(self) -> None:
        def vacuum_db(db: SqliteDatabase) -> None:
            logger.info("Running database vacuum")
            db.execute_sql("VACUUM;")

            try:
                with open(f"{CONFIG_DIR}/.vacuum", "w") as f:
                    f.write(str(datetime.datetime.now().timestamp()))
            except PermissionError:
                logger.error("Unable to write to /config to save DB state")

        def exit_if_unwritable(paths: tuple[str, ...]) -> None:
            unwritable = find_unwritable_database_path(paths)

            if unwritable is None:
                return

            logger.error(
                "Frigate is running as uid %s, gid %s and can't write to %s. Make "
                "sure it exists and is owned by that user, see "
                "https://docs.frigate.video/configuration/non_root#custom-database-location",
                os.getuid(),
                os.getgid(),
                unwritable,
            )
            sys.exit(1)

        db_path = self.config.database.path
        backup_path = db_path.replace("frigate.db", "backup.db")
        db_files = (db_path, f"{db_path}-wal", f"{db_path}-shm", backup_path)

        # the ownership sweep covers /config and /media/frigate only, so a
        # database kept elsewhere can still be owned by root after upgrading
        exit_if_unwritable(db_files[:3])

        # Run migrations (via frigate-core when available so core owns SQLite)
        if CoreCommsClient.probe():
            logger.info("Running SQLite migrations via frigate-core")
            boot_core = CoreCommsClient(self.config)
            try:
                boot_core.configure(self.config)
                if boot_core.db_init(run_vacuum_check=True):
                    for db_file in db_files:
                        if os.path.exists(db_file):
                            chown_to_runtime(db_file)
                    return
                logger.warning(
                    "frigate-core db_init failed; falling back to local Python migrations"
                )
            finally:
                boot_core.stop()

        # Migrate DB schema
        migrate_db = SqliteDatabase(db_path)

        # Run migrations
        del logging.getLogger("peewee_migrate").handlers[:]
        router = Router(migrate_db)

        if len(router.diff) > 0:
            logger.info("Making backup of DB before migrations...")
            exit_if_unwritable((backup_path,))
            shutil.copyfile(db_path, backup_path)

        router.run()

        # check if vacuum needs to be run
        if os.path.exists(f"{CONFIG_DIR}/.vacuum"):
            with open(f"{CONFIG_DIR}/.vacuum") as f:
                try:
                    timestamp = round(float(f.readline()))
                except Exception:
                    timestamp = 0

                if (
                    timestamp
                    < (
                        datetime.datetime.now() - datetime.timedelta(weeks=2)
                    ).timestamp()
                ):
                    vacuum_db(migrate_db)
        else:
            vacuum_db(migrate_db)

        migrate_db.close()

        # a root frigate service creates these as root; wal and shm recreated
        # later in the run are realigned by the per-boot /config sweep
        for db_file in db_files:
            if os.path.exists(db_file):
                chown_to_runtime(db_file)

    def start_stream_server(self) -> None:
        # live view works before any camera runs: the cameras are added by
        # the camera maintainer once their frame slots exist
        self.stream_server = StreamServer(self.config, self.stop_event)

    def start_recording_maintainer(self) -> None:
        # a thread of the main process: it takes the stream server's segment
        # reports, and the dispatcher stores the rows it sends
        self.recording_maintainer = ThreadGuard(
            "recording_maintainer",
            lambda: RecordingMaintainer(
                self.config,
                self.recording_stop_event,
                self.stream_server.take_segment_report,
            ),
            self.recording_stop_event,
        )
        self.recording_maintainer.start()

    def start_review_segment_maintainer(self) -> None:
        # a thread of the main process: the dispatcher it reports to must be
        # up, and the config it reads is the one the dispatcher corrects
        self.review_segment_maintainer = ThreadGuard(
            "review_segment_maintainer",
            lambda: ReviewSegmentMaintainer(self.config, self.stop_event),
            self.stop_event,
        )
        self.review_segment_maintainer.start()

    def bind_database(self) -> None:
        """Bind db to the main process."""
        # NOTE: all db accessing processes need to be created before the db can be bound to the main process
        self.db = SqliteVecQueueDatabase(
            self.config.database.path,
            pragmas={
                "auto_vacuum": "FULL",  # Does not defragment database
                "cache_size": -512 * 1000,  # 512MB of cache,
                "synchronous": "NORMAL",  # Safe when using WAL https://www.sqlite.org/pragma.html#pragma_synchronous
            },
            timeout=max(
                60,
                10
                * len([c for c in self.config.cameras.values() if c.enabled_in_config]),
            ),
            load_vec_extension=True,
        )
        models = [
            Event,
            Export,
            Notice,
            NoticeStats,
            Previews,
            Recordings,
            RecordingsToDelete,
            Regions,
            ReviewSegment,
            Timeline,
            User,
            Trigger,
        ]
        self.db.bind(models)

    def check_db_data_migrations(self) -> None:
        # check if vacuum needs to be run
        if not os.path.exists(f"{CONFIG_DIR}/.exports"):
            try:
                with open(f"{CONFIG_DIR}/.exports", "w") as f:
                    f.write(str(datetime.datetime.now().timestamp()))
            except PermissionError:
                logger.error("Unable to write to /config to save export state")

            migrate_exports(self.config.ffmpeg, list(self.config.cameras.keys()))

    def install_notice_registry(self) -> None:
        self.notice_registry = NoticeRegistry()
        install_registry(self.notice_registry)

    def init_embeddings_client(self) -> None:
        # Create a client for other processes to use
        self.embeddings = EmbeddingsContext(self.db)

    def init_inter_process_communicator(self) -> None:
        self.inter_process_communicator = InterProcessCommunicator()
        self.inter_config_updater = CameraConfigUpdatePublisher()
        self.event_metadata_updater = EventMetadataPublisher()
        self.inter_zmq_proxy = ZmqProxy()

    def init_onvif(self) -> None:
        self.onvif_controller = OnvifController(self.config, self.ptz_metrics)

    def init_dispatcher(self) -> None:
        comms: list[Communicator] = []

        if CoreCommsClient.probe():
            logger.info("Connecting comms to frigate-core control plane")
            core_client = CoreCommsClient(self.config)
            core_client.configure(self.config)
            comms.append(core_client)
        else:
            if self.config.mqtt.enabled:
                comms.append(MqttClient(self.config))

            notification_cameras = [
                c
                for c in self.config.cameras.values()
                if c.enabled and c.notifications.enabled_in_config
            ]

            if notification_cameras:
                comms.append(WebPushClient(self.config, self.stop_event))

            comms.append(WebSocketClient(self.config))

        comms.append(self.inter_process_communicator)

        self.dispatcher = Dispatcher(
            self.config,
            self.inter_config_updater,
            self.onvif_controller,
            self.ptz_metrics,
            comms,
            notice_registry=self.notice_registry,
        )
        self.dispatcher.start_communicators()

    def init_profile_manager(self) -> None:
        self.profile_manager = ProfileManager(
            self.config, self.inter_config_updater, self.dispatcher
        )
        self.dispatcher.profile_manager = self.profile_manager

    def start_detectors(self) -> None:
        runners = detector_runners(self.config)
        stats_paths = {
            runner.name: os.path.join(SHM_DIR, f"frigate_detector_{runner.index}")
            for runner in runners
        }
        embeddings_stats_path = os.path.join(
            SHM_DIR, "frigate_detector_embeddings.json"
        )
        self.inference_server = InferenceServer(
            runners,
            self.stop_event,
            stats_paths=stats_paths,
            embeddings_stats_path=embeddings_stats_path,
            embeddings_config=embeddings_server_config(
                self.config, embeddings_stats_path
            ),
            state_ipc={
                "proxy_pub": ZMQ_PROXY_PUB,
                "proxy_sub": ZMQ_PROXY_SUB,
                "comms": COMMS_SOCKET_ENDPOINT,
            },
        )

        for runner in runners:
            self.detectors[runner.name] = self.inference_server.create_handle(
                runner, stats_paths[runner.name]
            )

    def start_ptz_autotracker(self) -> None:
        self.ptz_autotracker_thread = PtzAutoTracker(
            self.config,
            self.onvif_controller,
            self.ptz_metrics,
            self.dispatcher,
            self.stop_event,
            inference_server=self.inference_server,
        )
        self.dispatcher.ptz_autotrack_handler = (
            self.ptz_autotracker_thread.handle_rust_actions
        )
        self.ptz_autotracker_thread.start()

    def start_detected_frames_processor(self) -> None:
        self.detected_frames_processor = DetectedFramesProxy(self.config)

    def start_output_sync(self) -> None:
        # JSMpeg, previews and Birdseye run in the stream server; this keeps
        # them on the config the dispatcher corrects
        self.output_sync = ThreadGuard(
            "output_sync",
            lambda: OutputConfigSync(self.config, self.stop_event, self.stream_server),
            self.stop_event,
        )
        self.output_sync.start()

    def start_embeddings_sync(self) -> None:
        # Embeddings, face recognition, LPR, bird/custom classification, and
        # triggers run in frigate-detector; this forwards live config updates.
        assert self.inference_server is not None
        server = self.inference_server
        self.embeddings_sync = ThreadGuard(
            "embeddings_sync",
            lambda: EmbeddingsConfigSync(self.config, self.stop_event, server),
            self.stop_event,
        )
        self.embeddings_sync.start()

    def start_genai_maintainer(self) -> None:
        # GenAI object/review descriptions, summaries, and provider-backed
        # embeddings/transcription callbacks run in a guarded main-process thread.
        def _factory() -> GenAiMaintainer:
            maintainer = GenAiMaintainer(
                self.config,
                self.embeddings_metrics,
                self.stop_event,
                self.embeddings,
            )
            self.dispatcher.genai_handler = maintainer
            if self.embeddings is not None:
                self.embeddings.genai_maintainer = maintainer
            return maintainer

        self.genai_maintainer = ThreadGuard(
            "genai_maintainer",
            _factory,
            self.stop_event,
        )
        self.genai_maintainer.start()

    def start_camera_processor(self) -> None:
        self.camera_maintainer = CameraMaintainer(
            self.config,
            self.detectors,
            self.camera_metrics,
            self.ptz_metrics,
            self.stop_event,
            self.metrics_manager,
            self.stream_server,
        )
        self.camera_maintainer.start()

    def start_timeline_processor(self) -> None:
        self.timeline_processor = TimelineProcessor(
            self.config, self.timeline_queue, self.stop_event
        )
        self.timeline_processor.start()

    def start_event_processor(self) -> None:
        self.event_processor = EventProcessor(
            self.config,
            self.timeline_queue,
            self.stop_event,
        )
        self.event_processor.start()

    def start_event_cleanup(self) -> None:
        self.event_cleanup = EventCleanup(self.config, self.stop_event, self.db)
        self.event_cleanup.start()

    def start_record_cleanup(self) -> None:
        self.record_cleanup = RecordingCleanup(self.config, self.stop_event)
        self.record_cleanup.start()

    def start_storage_maintainer(self) -> None:
        self.storage_maintainer = StorageMaintainer(self.config, self.stop_event)
        self.storage_maintainer.start()

    def start_stats_emitter(self) -> None:
        self.stats_emitter = StatsEmitter(
            self.config,
            stats_init(
                self.config,
                self.camera_metrics,
                self.embeddings_metrics,
                self.detectors,
                self.processes,
                self.storage_maintainer,
                embeddings_stats_reader=(
                    self.inference_server.embeddings_stats
                    if self.inference_server is not None
                    else None
                ),
            ),
            self.stop_event,
        )
        self.stats_emitter.start()

    def start_watchdog(self) -> None:
        self.frigate_watchdog = FrigateWatchdog(self.detectors, self.stop_event)
        self.frigate_watchdog.start()

    def init_auth(self) -> None:
        if self.config.auth.enabled:
            if (
                User.select().count() == 0
                or User.select()
                .where((User.username == "admin") & (User.password_hash == ""))
                .exists()
            ):
                password = secrets.token_hex(16)
                password_hash = hash_password(
                    password, iterations=self.config.auth.hash_iterations
                )
                User.insert(
                    {
                        User.username: "admin",
                        User.role: "admin",
                        User.password_hash: password_hash,
                        User.notification_tokens: [],
                    }
                ).on_conflict(
                    conflict_target=[User.username],
                    update={User.password_hash: password_hash},
                ).execute()

                self.config.auth.admin_first_time_login = True

                logger.info("********************************************************")
                logger.info("********************************************************")
                logger.info("***    Auth is enabled, but no users exist.          ***")
                logger.info("***    Created a default user:                       ***")
                logger.info("***    User: admin                                   ***")
                logger.info(f"***    Password: {password}   ***")
                logger.info("********************************************************")
                logger.info("********************************************************")
            elif self.config.auth.reset_admin_password:
                password = secrets.token_hex(16)
                password_hash = hash_password(
                    password, iterations=self.config.auth.hash_iterations
                )
                User.replace(
                    username="admin",
                    role="admin",
                    password_hash=password_hash,
                    password_changed_at=datetime.datetime.now(),
                    notification_tokens=[],
                ).execute()

                logger.info("********************************************************")
                logger.info("********************************************************")
                logger.info("***    Reset admin password set in the config.       ***")
                logger.info(f"***    Password: {password}   ***")
                logger.info("********************************************************")
                logger.info("********************************************************")
        else:
            # Notification registrations store tokens on the admin row. Its
            # empty password hash marks it for a generated password if auth
            # is enabled later.
            if User.select().count() == 0:
                User.insert(
                    {
                        User.username: "admin",
                        User.role: "admin",
                        User.password_hash: "",
                        User.notification_tokens: [],
                    }
                ).execute()

    def start(self) -> None:
        logger.info(f"Starting Frigate ({VERSION})")

        # Ensure global state.
        self.ensure_dirs()

        # Set soft file limits.
        set_file_limit()

        # Start frigate services.
        self.init_debug_replay_manager()
        self.init_camera_metrics()
        self.init_queues()
        self.init_database()
        self.init_onvif()
        self.start_stream_server()
        self.start_detectors()
        self.bind_database()
        self.check_db_data_migrations()
        self.install_notice_registry()

        # Clean up any stale replay camera artifacts (filesystem + DB)
        cleanup_replay_cameras()

        # Reap any Export rows still marked in_progress from a previous
        # session (crash, kill, broken migration). Runs synchronously before
        # uvicorn binds so no API request can observe a stale row.
        reap_stale_exports()

        self.init_inter_process_communicator()
        self.init_dispatcher()
        self.init_profile_manager()

        # workers get a copy of the config and can miss the broadcast below, so
        # apply both layers here. must stay after init_profile_manager(), which
        # snapshots the base config that profile deactivation resets to
        self.profile_manager.restore_persisted_profile_to_config()
        self.dispatcher.reapply_runtime_state_to_config()
        if self.dispatcher.core_client is not None:
            self.dispatcher.core_client.configure(self.config)
            self.stream_server.set_segment_report_callback(
                self.dispatcher.core_client.send_segment_report
            )

        self.init_embeddings_client()
        self.start_output_sync()
        self.start_embeddings_sync()
        self.start_genai_maintainer()
        self.start_ptz_autotracker()
        self.start_detected_frames_processor()

        self._core_owns_bookkeeping = False
        if (
            self.dispatcher.core_client is not None
            and self.dispatcher.core_client.start_bookkeeping(run_vacuum_check=False)
        ):
            self._core_owns_bookkeeping = True
            self.storage_maintainer = CoreStorageProxy(self.dispatcher.core_client)
            self.stats_emitter = CoreStatsProxy(
                self.dispatcher.core_client, self.config
            )
            self.start_camera_processor()
        else:
            self.start_review_segment_maintainer()
            self.start_recording_maintainer()
            self.start_camera_processor()
            self.start_storage_maintainer()
            self.start_stats_emitter()
            self.start_timeline_processor()
            self.start_event_processor()
            self.start_event_cleanup()
            self.start_record_cleanup()
        self.start_watchdog()

        # publish for the embeddings process, which starts
        # before the config can be corrected, and for the retained MQTT states
        self.profile_manager.restore_persisted_profile()
        self.dispatcher.restore_runtime_state()

        self.init_auth()

        try:
            uvicorn.run(
                create_fastapi_app(
                    self.config,
                    self.db,
                    self.embeddings,
                    self.detected_frames_processor,
                    self.storage_maintainer,
                    self.onvif_controller,
                    self.stats_emitter,
                    self.event_metadata_updater,
                    self.inter_config_updater,
                    self.replay_manager,
                    self.dispatcher,
                    self.profile_manager,
                    config_holder=self.config_holder,
                    notice_registry=self.notice_registry,
                ),
                host="127.0.0.1",
                port=5001,
                log_level="error",
                # outlive the HTTP server's 55s idle keepalive so it closes idle connections first
                timeout_keep_alive=75,
                # don't let open streaming requests (e.g. /logs?stream=true) block shutdown
                timeout_graceful_shutdown=2,
            )
        finally:
            self.stop()

    def stop(self) -> None:
        logger.info("Stopping...")

        # used by the docker healthcheck
        Path("/dev/shm/.frigate-is-stopping").touch()

        # Cancel any running motion search jobs before setting stop_event
        stop_all_motion_search_jobs()

        self.stop_event.set()

        # stop the onvif controller
        if self.onvif_controller:
            self.onvif_controller.close()

        # Stop cameras and frame/review pipelines first so the stream server can
        # finalize active recording segments and the recording maintainer can
        # flush them out of cache before slower background teardown runs.
        self.frigate_watchdog.join()
        self.camera_maintainer.join()

        self.detected_frames_processor.close()

        if self._core_owns_bookkeeping and self.dispatcher.core_client is not None:
            self.output_sync.join()
            self.embeddings_sync.join()
            self.genai_maintainer.join()
            self.dispatcher.core_client.stop_before_recording_flush()
            self.stream_server.stop()
            self.dispatcher.core_client.flush_recordings_and_stop()
        else:
            self.timeline_processor.join()
            self.event_processor.join()
            empty_and_close_queue(self.timeline_queue)
            logger.info("Timeline queue closed")

            self.output_sync.join()
            self.embeddings_sync.join()
            self.genai_maintainer.join()
            self.review_segment_maintainer.join()

            # set an end_time on entries without an end_time before flushing recordings
            now = datetime.datetime.now().timestamp()
            Event.update(end_time=now, has_snapshot=False).where(
                Event.end_time == None
            ).execute()
            ReviewSegment.update(end_time=now).where(
                ReviewSegment.end_time == None
            ).execute()

            # Stop the stream server before the recording maintainer so active
            # segments finish, report their metadata, and get moved out of cache
            # while the dispatcher, IPC, and database are still running.
            self.stream_server.stop()

            self.recording_stop_event.set()
            self.recording_maintainer.join()

        if self.inference_server is not None:
            self.inference_server.stop()

        self.dispatcher.stop()
        self.ptz_autotracker_thread.join()

        if not self._core_owns_bookkeeping:
            self.event_cleanup.join()
            self.record_cleanup.join()
            self.stats_emitter.join()
            self.storage_maintainer.join()

        for ptz_metrics in self.ptz_metrics.values():
            ptz_metrics.close()

        self.db.stop()

        # Save embeddings stats to disk
        if self.embeddings:
            self.embeddings.stop()

        # Stop Communicators
        self.inter_process_communicator.stop()
        self.inter_config_updater.stop()
        self.event_metadata_updater.stop()
        self.inter_zmq_proxy.stop()

        _stop_logging()
        self.metrics_manager.shutdown()
