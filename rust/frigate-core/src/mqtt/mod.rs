//! Async MQTT 3.1.1 client worker with TLS/mTLS, LWT, retained-state replay,
//! echo-loop command filtering, and clean `"stopped"` shutdown flush.

pub mod packet;

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_rustls::TlsConnector;

use crate::config::{CoreConfig, MqttConfig};
use packet::{Packet, Will, encode, read_packet_buffered, try_decode_packet};

pub const MQTT_KEEPALIVE_SECS: u16 = 60;
pub const MQTT_RECONNECT_INTERVAL: Duration = Duration::from_secs(10);
pub const MQTT_SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);
pub const MQTT_ON_CONNECT_RATE_LIMIT: Duration = Duration::from_secs(1);

pub type CommandFilter = Arc<dyn Fn(&str) -> bool + Send + Sync>;
pub type MessageCallback = Arc<dyn Fn(String, String) + Send + Sync>;
pub type SubAckCallback = Arc<dyn Fn() + Send + Sync>;

enum MqttStream {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl AsyncRead for MqttStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        match &mut *self {
            MqttStream::Plain(s) => Pin::new(s).poll_read(cx, buf),
            MqttStream::Tls(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for MqttStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        match &mut *self {
            MqttStream::Plain(s) => Pin::new(s).poll_write(cx, buf),
            MqttStream::Tls(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match &mut *self {
            MqttStream::Plain(s) => Pin::new(s).poll_flush(cx),
            MqttStream::Tls(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        match &mut *self {
            MqttStream::Plain(s) => Pin::new(s).poll_shutdown(cx),
            MqttStream::Tls(s) => Pin::new(s).poll_shutdown(cx),
        }
    }
}

#[derive(Debug)]
struct NoCertVerify;

impl ServerCertVerifier for NoCertVerify {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![
            SignatureScheme::RSA_PKCS1_SHA256,
            SignatureScheme::RSA_PKCS1_SHA384,
            SignatureScheme::RSA_PKCS1_SHA512,
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::RSA_PSS_SHA256,
            SignatureScheme::RSA_PSS_SHA384,
            SignatureScheme::RSA_PSS_SHA512,
            SignatureScheme::ED25519,
        ]
    }
}

async fn connect_stream(cfg: &MqttConfig) -> Result<MqttStream, String> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let tcp = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(&addr))
        .await
        .map_err(|_| format!("MQTT TCP connect to {addr} timed out"))?
        .map_err(|e| format!("MQTT TCP connect to {addr} failed: {e}"))?;
    let _ = tcp.set_nodelay(true);

    let Some(ca_path) = &cfg.tls_ca_certs else {
        return Ok(MqttStream::Plain(tcp));
    };

    let mut roots = RootCertStore::empty();
    let ca_bytes = fs::read(ca_path)
        .map_err(|e| format!("failed reading MQTT CA {}: {e}", ca_path.display()))?;
    for cert in CertificateDer::pem_slice_iter(&ca_bytes) {
        let cert = cert.map_err(|e| format!("invalid CA cert PEM: {e}"))?;
        roots
            .add(cert)
            .map_err(|e| format!("failed adding CA cert: {e}"))?;
    }

    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let base_builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed initializing TLS protocol versions: {e}"))?;
    let builder = if cfg.tls_insecure {
        base_builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoCertVerify))
    } else {
        base_builder.with_root_certificates(roots)
    };

    let tls_cfg = match (&cfg.tls_client_cert, &cfg.tls_client_key) {
        (Some(cert_path), Some(key_path)) => {
            let cert_bytes = fs::read(cert_path)
                .map_err(|e| format!("failed reading client cert {}: {e}", cert_path.display()))?;
            let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&cert_bytes)
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("invalid client cert PEM: {e}"))?;
            let key_bytes = fs::read(key_path)
                .map_err(|e| format!("failed reading client key {}: {e}", key_path.display()))?;
            let key = PrivateKeyDer::from_pem_slice(&key_bytes)
                .map_err(|e| format!("invalid client key PEM: {e}"))?;
            builder
                .with_client_auth_cert(certs, key)
                .map_err(|e| format!("invalid mTLS client auth: {e}"))?
        }
        _ => builder.with_no_client_auth(),
    };

    let server_name = ServerName::try_from(cfg.host.clone())
        .map_err(|_| format!("invalid MQTT TLS server name: {}", cfg.host))?;
    let connector = TlsConnector::from(Arc::new(tls_cfg));
    let tls = tokio::time::timeout(Duration::from_secs(10), connector.connect(server_name, tcp))
        .await
        .map_err(|_| "MQTT TLS handshake timed out".to_string())?
        .map_err(|e| format!("MQTT TLS handshake failed: {e}"))?;
    Ok(MqttStream::Tls(Box::new(tls)))
}

#[derive(Debug)]
struct OutboundPublish {
    topic: String,
    payload: Vec<u8>,
    retain: bool,
    qos_override: Option<u8>,
}

enum WorkerCmd {
    Publish(OutboundPublish),
    Shutdown(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct MqttHandle {
    tx: mpsc::UnboundedSender<WorkerCmd>,
}

impl MqttHandle {
    pub fn spawn(
        config: Arc<RwLock<CoreConfig>>,
        is_command: CommandFilter,
        on_message: MessageCallback,
        on_suback: SubAckCallback,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(run_worker(config, rx, is_command, on_message, on_suback));
        Self { tx }
    }

    pub fn publish(&self, topic: &str, payload: Vec<u8>, retain: bool) {
        let _ = self.tx.send(WorkerCmd::Publish(OutboundPublish {
            topic: topic.to_string(),
            payload,
            retain,
            qos_override: None,
        }));
    }

    pub async fn shutdown(&self) {
        let (done_tx, done_rx) = oneshot::channel();
        if self.tx.send(WorkerCmd::Shutdown(done_tx)).is_ok() {
            let _ = tokio::time::timeout(
                MQTT_SHUTDOWN_FLUSH_TIMEOUT + Duration::from_secs(1),
                done_rx,
            )
            .await;
        }
    }
}

/// Build the full list of initial retained topics published on `SUBACK`,
/// matching `frigate/comms/mqtt.py:_publish_retained_state`.
pub fn build_initial_retained_publishes(cfg: &CoreConfig) -> Vec<(String, Vec<u8>, bool)> {
    let mut out = Vec::new();
    let on_off = |b: bool| if b { b"ON".to_vec() } else { b"OFF".to_vec() };

    for (name, cam) in &cfg.cameras {
        if !cam.enabled_in_config {
            continue;
        }
        out.push((format!("{name}/enabled/state"), on_off(cam.enabled), true));
        out.push((
            format!("{name}/recordings/state"),
            on_off(cam.record.enabled),
            true,
        ));
        out.push((
            format!("{name}/snapshots/state"),
            on_off(cam.snapshots_enabled),
            true,
        ));
        out.push((
            format!("{name}/audio/state"),
            on_off(cam.audio.enabled),
            true,
        ));
        out.push((
            format!("{name}/audio_transcription/state"),
            on_off(cam.audio_transcription.enabled),
            true,
        ));
        out.push((
            format!("{name}/detect/state"),
            on_off(cam.detect_enabled),
            true,
        ));
        out.push((
            format!("{name}/motion/state"),
            on_off(cam.motion_enabled),
            true,
        ));
        out.push((
            format!("{name}/improve_contrast/state"),
            on_off(cam.motion_improve_contrast),
            true,
        ));
        out.push((
            format!("{name}/ptz_autotracker/state"),
            on_off(cam.ptz_autotracker.enabled),
            true,
        ));
        out.push((
            format!("{name}/motion_threshold/state"),
            cam.motion_threshold.to_string().into_bytes(),
            true,
        ));
        out.push((
            format!("{name}/motion_contour_area/state"),
            cam.motion_contour_area.to_string().into_bytes(),
            true,
        ));
        out.push((
            format!("{name}/birdseye/state"),
            on_off(cam.birdseye_enabled),
            true,
        ));
        out.push((
            format!("{name}/birdseye_modes/state"),
            cam.birdseye_mode.as_bytes().to_vec(),
            true,
        ));
        out.push((
            format!("{name}/review_alerts/state"),
            on_off(cam.review_alerts.enabled),
            true,
        ));
        out.push((
            format!("{name}/review_detections/state"),
            on_off(cam.review_detections.enabled),
            true,
        ));
        out.push((
            format!("{name}/object_descriptions/state"),
            on_off(cam.object_descriptions.enabled),
            true,
        ));
        out.push((
            format!("{name}/review_descriptions/state"),
            on_off(cam.review_descriptions.enabled),
            true,
        ));

        for (mask_name, mask_cfg) in &cam.motion_masks {
            out.push((
                format!("{name}/motion_mask/{mask_name}/state"),
                on_off(mask_cfg.enabled),
                true,
            ));
        }
        for (mask_name, mask_cfg) in &cam.object_masks {
            out.push((
                format!("{name}/object_mask/{mask_name}/state"),
                on_off(mask_cfg.enabled),
                true,
            ));
        }
        for (zone_name, zone_cfg) in &cam.zones {
            out.push((
                format!("{name}/zone/{zone_name}/state"),
                on_off(zone_cfg.enabled),
                true,
            ));
        }

        // Non-retained motion reset
        out.push((format!("{name}/motion"), b"OFF".to_vec(), false));
    }

    if cfg.notifications_enabled_in_config() {
        out.push((
            "notifications/state".to_string(),
            on_off(cfg.notifications.enabled),
            true,
        ));
    }

    let profile = cfg.active_profile.as_deref().unwrap_or("none");
    out.push((
        "profile/state".to_string(),
        profile.as_bytes().to_vec(),
        true,
    ));
    out.push(("available".to_string(), b"online".to_vec(), true));
    out
}

/// Ordered newest-wins map for retained messages buffered while disconnected.
#[derive(Default)]
struct PendingRetained {
    order: VecDeque<String>,
    map: HashMap<String, OutboundPublish>,
}

impl PendingRetained {
    fn insert(&mut self, msg: OutboundPublish) {
        if !self.map.contains_key(&msg.topic) {
            self.order.push_back(msg.topic.clone());
        }
        self.map.insert(msg.topic.clone(), msg);
    }

    fn drain_all(&mut self) -> Vec<OutboundPublish> {
        let mut out = Vec::with_capacity(self.order.len());
        while let Some(topic) = self.order.pop_front() {
            if let Some(msg) = self.map.remove(&topic) {
                out.push(msg);
            }
        }
        out
    }
}

async fn run_worker(
    config: Arc<RwLock<CoreConfig>>,
    mut rx: mpsc::UnboundedReceiver<WorkerCmd>,
    is_command: CommandFilter,
    on_message: MessageCallback,
    on_suback: SubAckCallback,
) {
    let mut pending_retained = PendingRetained::default();
    let mut next_packet_id: u16 = 1;
    let mut last_on_connect: Option<Instant> = None;

    loop {
        let mqtt_cfg = config.read().unwrap().mqtt.clone();
        if !mqtt_cfg.enabled || mqtt_cfg.host.is_empty() {
            match rx.recv().await {
                Some(WorkerCmd::Publish(msg)) => {
                    if msg.retain {
                        pending_retained.insert(msg);
                    }
                }
                Some(WorkerCmd::Shutdown(done)) => {
                    let _ = done.send(());
                    return;
                }
                None => return,
            }
            continue;
        }

        let mut stream = match connect_stream(&mqtt_cfg).await {
            Ok(s) => s,
            Err(e) => {
                warning!("{e}; retrying in {}s", MQTT_RECONNECT_INTERVAL.as_secs());
                if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                    return;
                }
                continue;
            }
        };

        let prefix = mqtt_cfg.topic_prefix.clone();
        let lwt_topic = format!("{prefix}/available");
        let connect_pkt = Packet::Connect {
            client_id: mqtt_cfg.client_id.clone(),
            keep_alive: MQTT_KEEPALIVE_SECS,
            clean_session: true,
            will: Some(Will {
                topic: lwt_topic.clone(),
                payload: b"offline".to_vec(),
                qos: 1,
                retain: true,
            }),
            username: mqtt_cfg.user.clone(),
            password: mqtt_cfg.password.clone(),
        };

        if let Err(e) = stream.write_all(&encode(&connect_pkt)).await {
            warning!("MQTT CONNECT write failed: {e}");
            if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                return;
            }
            continue;
        }

        let mut read_buf: Vec<u8> = Vec::with_capacity(4096);

        match tokio::time::timeout(
            Duration::from_secs(10),
            read_packet_buffered(&mut stream, &mut read_buf),
        )
        .await
        {
            Ok(Ok(Packet::ConnAck { return_code: 0, .. })) => {
                info!(
                    "Connected to MQTT broker {}:{}",
                    mqtt_cfg.host, mqtt_cfg.port
                );
            }
            Ok(Ok(Packet::ConnAck { return_code, .. })) => {
                error!("MQTT broker rejected connection with code {return_code}");
                if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                    return;
                }
                continue;
            }
            Ok(Ok(other)) => {
                warning!("Expected CONNACK, got {other:?}");
                if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                    return;
                }
                continue;
            }
            Ok(Err(e)) => {
                warning!("MQTT CONNACK read error: {e}");
                if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                    return;
                }
                continue;
            }
            Err(_) => {
                warning!("MQTT CONNACK timed out");
                if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                    return;
                }
                continue;
            }
        }

        // Subscribe to `<topic_prefix>/#`
        let sub_id = alloc_id(&mut next_packet_id);
        let sub_pkt = Packet::Subscribe {
            packet_id: sub_id,
            topic_filter: format!("{prefix}/#"),
            qos: mqtt_cfg.qos.min(1),
        };
        if let Err(e) = stream.write_all(&encode(&sub_pkt)).await {
            warning!("MQTT SUBSCRIBE write failed: {e}");
            if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
                return;
            }
            continue;
        }

        let mut subscription_ready = false;
        let mut inflight: HashMap<u16, OutboundPublish> = HashMap::new();
        let mut ping_interval =
            tokio::time::interval(Duration::from_secs((MQTT_KEEPALIVE_SECS / 2) as u64));
        ping_interval.tick().await; // consume immediate first tick

        let mut shutdown_tx: Option<oneshot::Sender<()>> = None;

        'session: loop {
            // Drain any complete packets already buffered before waiting on the socket.
            loop {
                match try_decode_packet(&mut read_buf) {
                    Ok(Some(Packet::SubAck { packet_id, .. })) if packet_id == sub_id => {
                        subscription_ready = true;
                        debug!("MQTT SUBACK received, flushing retained state");
                        let initial = {
                            let cfg_guard = config.read().unwrap();
                            build_initial_retained_publishes(&cfg_guard)
                        };
                        for (t, p, r) in initial {
                            if send_publish(
                                &mut stream,
                                &prefix,
                                mqtt_cfg.qos,
                                &mut next_packet_id,
                                &mut inflight,
                                OutboundPublish {
                                    topic: t,
                                    payload: p,
                                    retain: r,
                                    qos_override: None,
                                },
                            )
                            .await
                            .is_err()
                            {
                                break 'session;
                            }
                        }
                        for buffered in pending_retained.drain_all() {
                            if send_publish(
                                &mut stream,
                                &prefix,
                                mqtt_cfg.qos,
                                &mut next_packet_id,
                                &mut inflight,
                                buffered,
                            )
                            .await
                            .is_err()
                            {
                                break 'session;
                            }
                        }
                        on_suback();
                    }
                    Ok(Some(Packet::PubAck { packet_id })) => {
                        inflight.remove(&packet_id);
                    }
                    Ok(Some(Packet::Publish {
                        topic,
                        payload,
                        qos,
                        packet_id,
                        ..
                    })) => {
                        if qos == 1
                            && let Some(pid) = packet_id
                        {
                            let _ = stream
                                .write_all(&encode(&Packet::PubAck { packet_id: pid }))
                                .await;
                        }
                        let expected_prefix = format!("{prefix}/");
                        if let Some(sub_topic) = topic.strip_prefix(&expected_prefix)
                            && is_command(sub_topic)
                        {
                            if sub_topic == "onConnect" {
                                let now = Instant::now();
                                if last_on_connect.is_some_and(|t| {
                                    now.duration_since(t) < MQTT_ON_CONNECT_RATE_LIMIT
                                }) {
                                    continue;
                                }
                                last_on_connect = Some(now);
                            }
                            let text = String::from_utf8_lossy(&payload).into_owned();
                            on_message(sub_topic.to_string(), text);
                        }
                    }
                    Ok(Some(Packet::PingResp)) | Ok(Some(Packet::SubAck { .. })) => {}
                    Ok(Some(Packet::PingReq)) => {
                        let _ = stream.write_all(&encode(&Packet::PingResp)).await;
                    }
                    Ok(Some(_)) | Err(_) => {
                        warning!("MQTT connection lost; reconnecting");
                        break 'session;
                    }
                    Ok(None) => break,
                }
            }

            // Ensure spare capacity so `read_buf` never sees a full Vec and returns Ok(0).
            if read_buf.capacity() - read_buf.len() < 4096 {
                read_buf.reserve(4096);
            }

            // Cancel-safe socket read into persistent `read_buf` alongside outbound publishes.
            tokio::select! {
                read_res = stream.read_buf(&mut read_buf) => {
                    match read_res {
                        Ok(0) | Err(_) => {
                            warning!("MQTT connection lost; reconnecting");
                            break 'session;
                        }
                        Ok(_) => {}
                    }
                }
                cmd = rx.recv() => {
                    match cmd {
                        Some(WorkerCmd::Publish(msg)) => {
                            if !subscription_ready {
                                if msg.retain {
                                    pending_retained.insert(msg);
                                }
                                continue;
                            }
                            if send_publish(&mut stream, &prefix, mqtt_cfg.qos, &mut next_packet_id, &mut inflight, msg).await.is_err() {
                                break 'session;
                            }
                        }
                        Some(WorkerCmd::Shutdown(done)) => {
                            shutdown_tx = Some(done);
                            break 'session;
                        }
                        None => return,
                    }
                }
                _ = ping_interval.tick() => {
                    if stream.write_all(&encode(&Packet::PingReq)).await.is_err() {
                        break 'session;
                    }
                }
            }
        }

        if let Some(done) = shutdown_tx {
            // Publish retained "stopped" with QoS 1 and wait up to 5s for PUBACK
            let pid = alloc_id(&mut next_packet_id);
            let stopped = Packet::Publish {
                dup: false,
                qos: 1,
                retain: true,
                topic: lwt_topic,
                packet_id: Some(pid),
                payload: b"stopped".to_vec(),
            };
            if stream.write_all(&encode(&stopped)).await.is_ok() {
                let deadline = Instant::now() + MQTT_SHUTDOWN_FLUSH_TIMEOUT;
                while Instant::now() < deadline {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    match tokio::time::timeout(
                        rem,
                        read_packet_buffered(&mut stream, &mut read_buf),
                    )
                    .await
                    {
                        Ok(Ok(Packet::PubAck { packet_id })) if packet_id == pid => break,
                        Ok(Ok(_)) => continue,
                        _ => break,
                    }
                }
                let _ = stream.write_all(&encode(&Packet::Disconnect)).await;
                let _ = stream.shutdown().await;
            }
            let _ = done.send(());
            return;
        }

        // Re-queue any unacked QoS 1 retained messages so they replay on reconnect
        for (_, msg) in inflight {
            if msg.retain {
                pending_retained.insert(msg);
            }
        }

        if wait_or_buffer(&mut rx, &mut pending_retained, MQTT_RECONNECT_INTERVAL).await {
            return;
        }
    }
}

fn alloc_id(counter: &mut u16) -> u16 {
    let id = *counter;
    *counter = counter.wrapping_add(1);
    if *counter == 0 {
        *counter = 1;
    }
    id
}

async fn send_publish(
    stream: &mut MqttStream,
    prefix: &str,
    default_qos: u8,
    next_id: &mut u16,
    inflight: &mut HashMap<u16, OutboundPublish>,
    msg: OutboundPublish,
) -> Result<(), String> {
    let qos = msg.qos_override.unwrap_or(default_qos).min(1);
    let packet_id = if qos > 0 {
        Some(alloc_id(next_id))
    } else {
        None
    };
    let full_topic = format!("{prefix}/{}", msg.topic);
    let pkt = Packet::Publish {
        dup: false,
        qos,
        retain: msg.retain,
        topic: full_topic,
        packet_id,
        payload: msg.payload.clone(),
    };
    if let Some(pid) = packet_id {
        inflight.insert(pid, msg);
    }
    stream
        .write_all(&encode(&pkt))
        .await
        .map_err(|e| format!("MQTT PUBLISH write failed: {e}"))
}

async fn wait_or_buffer(
    rx: &mut mpsc::UnboundedReceiver<WorkerCmd>,
    pending_retained: &mut PendingRetained,
    dur: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + dur;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return false;
        }
        match tokio::time::timeout(deadline - now, rx.recv()).await {
            Ok(Some(WorkerCmd::Publish(msg))) => {
                if msg.retain {
                    pending_retained.insert(msg);
                }
            }
            Ok(Some(WorkerCmd::Shutdown(done))) => {
                let _ = done.send(());
                return true;
            }
            Ok(None) => return true,
            Err(_) => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraCoreConfig;
    use crate::mqtt::packet::read_packet;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn mqtt_worker_lifecycle_connect_suback_command_and_clean_stop() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let broker = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            // Read CONNECT
            let n = sock.read(&mut buf).await.unwrap();
            assert_eq!(buf[0], 0x10);
            let connect_str = String::from_utf8_lossy(&buf[..n]);
            assert!(connect_str.contains("frigate/available"));
            assert!(connect_str.contains("offline"));
            // Send CONNACK
            sock.write_all(&encode(&Packet::ConnAck {
                session_present: false,
                return_code: 0,
            }))
            .await
            .unwrap();

            // Read SUBSCRIBE
            let _n = sock.read(&mut buf).await.unwrap();
            assert_eq!(buf[0], 0x82);
            let sub_id = u16::from_be_bytes([buf[2], buf[3]]);
            // Send SUBACK
            sock.write_all(&encode(&Packet::SubAck {
                packet_id: sub_id,
                return_codes: vec![0],
            }))
            .await
            .unwrap();

            // Inject a command from broker AND an echoed non-command publish
            sock.write_all(&encode(&Packet::Publish {
                dup: false,
                qos: 0,
                retain: false,
                topic: "frigate/front/detect/set".to_string(),
                packet_id: None,
                payload: b"OFF".to_vec(),
            }))
            .await
            .unwrap();
            sock.write_all(&encode(&Packet::Publish {
                dup: false,
                qos: 0,
                retain: false,
                topic: "frigate/front/motion".to_string(),
                packet_id: None,
                payload: b"ON".to_vec(),
            }))
            .await
            .unwrap();

            // Collect published topics until DISCONNECT
            let mut seen_topics = Vec::new();
            let mut saw_stopped = false;
            while let Ok(pkt) = read_packet(&mut sock).await {
                match pkt {
                    Packet::Publish {
                        topic,
                        payload,
                        qos,
                        packet_id,
                        retain,
                        ..
                    } => {
                        if qos == 1
                            && let Some(pid) = packet_id
                        {
                            let _ = sock
                                .write_all(&encode(&Packet::PubAck { packet_id: pid }))
                                .await;
                        }
                        if topic == "frigate/available" && payload == b"stopped" && retain {
                            saw_stopped = true;
                        }
                        seen_topics.push((topic, payload, retain));
                    }
                    Packet::Disconnect => break,
                    _ => {}
                }
            }
            (seen_topics, saw_stopped)
        });

        let mut cfg = CoreConfig::default();
        cfg.mqtt.enabled = true;
        cfg.mqtt.host = "127.0.0.1".to_string();
        cfg.mqtt.port = port;
        cfg.cameras
            .insert("front".to_string(), CameraCoreConfig::default());

        let received = Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
        let recv_clone = received.clone();
        let subacked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sub_clone = subacked.clone();

        let handle = MqttHandle::spawn(
            Arc::new(RwLock::new(cfg)),
            Arc::new(|t| t.ends_with("/set")),
            Arc::new(move |t, p| {
                recv_clone.lock().unwrap().push((t, p));
            }),
            Arc::new(move || {
                sub_clone.store(true, std::sync::atomic::Ordering::Release);
            }),
        );

        // Wait until SUBACK + command processed
        for _ in 0..50 {
            if subacked.load(std::sync::atomic::Ordering::Acquire)
                && !received.lock().unwrap().is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        handle.publish("events", b"{\"type\":\"new\"}".to_vec(), false);
        tokio::time::sleep(Duration::from_millis(50)).await;
        handle.shutdown().await;

        let (seen, saw_stopped) = broker.await.unwrap();
        assert!(
            saw_stopped,
            "clean shutdown must publish retained 'stopped'"
        );
        assert!(
            seen.iter()
                .any(|(t, p, r)| t == "frigate/available" && p == b"online" && *r)
        );
        assert!(
            seen.iter()
                .any(|(t, p, r)| t == "frigate/front/detect/state" && p == b"ON" && *r)
        );
        assert!(
            seen.iter()
                .any(|(t, p, r)| t == "frigate/front/motion" && p == b"OFF" && !*r)
        );
        assert!(
            seen.iter()
                .any(|(t, p, _)| t == "frigate/events" && p == b"{\"type\":\"new\"}")
        );

        // Echoed `front/motion` was filtered out; only `front/detect/set` reached callback
        let cmds = received.lock().unwrap();
        assert_eq!(
            *cmds,
            vec![("front/detect/set".to_string(), "OFF".to_string())]
        );
    }
}
