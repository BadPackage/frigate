//! Messages to Frigate's main process over its ZeroMQ sockets, in the
//! formats its Python clients use:
//!
//! - requests to the REP socket of the inter process communicator, a JSON
//!   `[topic, payload]` answered by a JSON reply (InterProcessRequestor);
//!   the dispatcher turns these into MQTT and WebSocket messages;
//! - publications to the detection proxy, `<topic> <json>` strings
//!   (DetectionPublisher), which recording and review subscribe to.
//!
//! One thread owns both sockets. Senders hand it messages through a bounded
//! queue and never wait on the main process; when it falls behind, messages
//! are dropped rather than stalling audio.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::time::Duration;

use serde_json::Value;

use crate::config::IpcConfig;
use crate::{debug, warning};

/// About ten seconds of every camera's audio messages.
const QUEUE: usize = 1024;
/// How long a request may wait for the main process before it's given up.
const TIMEOUT: Duration = Duration::from_secs(5);

enum Message {
    Request(String, Value),
    Publish(String, Value),
}

pub struct Ipc {
    queue: SyncSender<Message>,
    warned: AtomicBool,
}

impl Ipc {
    /// Starts the thread that connects to the sockets and sends.
    pub fn start(config: &IpcConfig) -> Self {
        let (queue, messages) = sync_channel(QUEUE);
        let config = config.clone();

        if let Err(e) = std::thread::Builder::new()
            .name("ipc".into())
            .spawn(move || run(&config, messages))
        {
            warning!("Can't start the IPC thread: {e}");
        }

        Self {
            queue,
            warned: AtomicBool::new(false),
        }
    }

    /// Sends `[topic, payload]` to the main process's dispatcher.
    pub fn request(&self, topic: impl Into<String>, payload: Value) {
        self.send(Message::Request(topic.into(), payload));
    }

    /// Publishes `payload` on a detection proxy topic.
    pub fn publish(&self, topic: impl Into<String>, payload: Value) {
        self.send(Message::Publish(topic.into(), payload));
    }

    fn send(&self, message: Message) {
        match self.queue.try_send(message) {
            Ok(()) => self.warned.store(false, Ordering::Relaxed),
            Err(TrySendError::Full(_)) => {
                if !self.warned.swap(true, Ordering::Relaxed) {
                    warning!("Frigate isn't taking audio messages, dropping them");
                }
            }
            Err(TrySendError::Disconnected(_)) => {}
        }
    }
}

fn run(config: &IpcConfig, messages: Receiver<Message>) {
    let context = zmq::Context::new();
    let sockets = connect(&context, config);
    let (requests, publisher) = match sockets {
        Ok(sockets) => sockets,
        Err(e) => {
            warning!("Can't connect to Frigate's sockets: {e}");
            return;
        }
    };

    for message in messages {
        match message {
            Message::Request(topic, payload) => {
                let body = Value::Array(vec![Value::String(topic), payload]).to_string();

                // a timed out reply is dropped; the relaxed REQ socket sends
                // the next request regardless
                let sent = requests
                    .send(body.as_bytes(), 0)
                    .and_then(|()| requests.recv_bytes(0));

                if let Err(e) = sent {
                    debug!("A request to Frigate failed: {e}");
                }
            }
            Message::Publish(topic, payload) => {
                if let Err(e) = publisher.send(format!("{topic} {payload}").as_bytes(), 0) {
                    debug!("Publishing {topic} failed: {e}");
                }
            }
        }
    }
}

fn connect(
    context: &zmq::Context,
    config: &IpcConfig,
) -> Result<(zmq::Socket, zmq::Socket), zmq::Error> {
    let timeout = TIMEOUT.as_millis() as i32;
    let requests = context.socket(zmq::REQ)?;
    requests.set_linger(0)?;
    requests.set_req_relaxed(true)?;
    requests.set_req_correlate(true)?;
    requests.set_rcvtimeo(timeout)?;
    requests.set_sndtimeo(timeout)?;
    requests.connect(&config.requests)?;

    let publisher = context.socket(zmq::PUB)?;
    publisher.set_linger(0)?;
    publisher.connect(&config.detections)?;
    Ok((requests, publisher))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_and_publications_use_the_python_formats() {
        let dir = std::env::temp_dir().join(format!("frigate-ipc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = IpcConfig {
            requests: format!("ipc://{}/comms", dir.display()),
            detections: format!("ipc://{}/pub", dir.display()),
        };
        let context = zmq::Context::new();
        let rep = context.socket(zmq::REP).unwrap();
        rep.set_rcvtimeo(5000).unwrap();
        rep.bind(&config.requests).unwrap();
        let sub = context.socket(zmq::SUB).unwrap();
        sub.set_rcvtimeo(5000).unwrap();
        sub.set_subscribe(b"detection/").unwrap();
        sub.bind(&config.detections).unwrap();

        let ipc = Ipc::start(&config);
        ipc.request("front/audio/rms", serde_json::json!(12.5));

        let request: Value = serde_json::from_slice(&rep.recv_bytes(0).unwrap()).unwrap();
        assert_eq!(request, serde_json::json!(["front/audio/rms", 12.5]));
        rep.send("[]", 0).unwrap();

        // a subscriber joining late misses what was sent before it, so keep
        // publishing until one arrives
        let message = loop {
            ipc.publish(
                "detection/audio",
                serde_json::json!(["front", 1.5, -20.0, ["bark"]]),
            );

            if let Ok(message) = sub.recv_bytes(zmq::DONTWAIT) {
                break message;
            }

            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(
            String::from_utf8(message).unwrap(),
            r#"detection/audio ["front",1.5,-20.0,["bark"]]"#
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
