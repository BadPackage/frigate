//! Connection limits, as nginx's worker_connections and keepalive_timeout.

use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::sync::OwnedSemaphorePermit;
use tokio::time::Instant;

pub const MAX_CONNECTIONS: usize = 4096;

/// Idle means no bytes either way and no request being answered.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(65);

pub struct Activity {
    started: Instant,
    last_ms: AtomicU64,
    busy: AtomicUsize,
}

impl Activity {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            last_ms: AtomicU64::new(0),
            busy: AtomicUsize::new(0),
        })
    }

    fn touch(&self) {
        let now = self.started.elapsed().as_millis() as u64;
        self.last_ms.store(now, Ordering::Relaxed);
    }

    pub fn request(self: &Arc<Self>) -> Busy {
        self.busy.fetch_add(1, Ordering::Relaxed);
        Busy(self.clone())
    }

    fn idle_for(&self) -> Option<Duration> {
        if self.busy.load(Ordering::Relaxed) > 0 {
            return None;
        }

        let last = Duration::from_millis(self.last_ms.load(Ordering::Relaxed));
        Some(self.started.elapsed().saturating_sub(last))
    }

    pub async fn idle(&self, limit: Duration) {
        loop {
            let wait = match self.idle_for() {
                Some(idle) if idle >= limit => return,
                Some(idle) => limit - idle,
                None => limit,
            };
            tokio::time::sleep(wait.max(Duration::from_millis(100))).await;
        }
    }
}

pub struct Busy(Arc<Activity>);

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.touch();
        self.0.busy.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct Watched<I> {
    io: I,
    _slot: OwnedSemaphorePermit,
    activity: Arc<Activity>,
}

impl<I> Watched<I> {
    pub fn new(io: I, activity: Arc<Activity>, slot: OwnedSemaphorePermit) -> Self {
        activity.touch();
        Self {
            io,
            activity,
            _slot: slot,
        }
    }
}

impl<I: AsyncRead + Unpin> AsyncRead for Watched<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let before = buf.filled().len();
        let polled = Pin::new(&mut self.io).poll_read(cx, buf);

        if buf.filled().len() > before {
            self.activity.touch();
        }

        polled
    }
}

impl<I: AsyncWrite + Unpin> AsyncWrite for Watched<I> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        data: &[u8],
    ) -> Poll<io::Result<usize>> {
        let polled = Pin::new(&mut self.io).poll_write(cx, data);

        if matches!(polled, Poll::Ready(Ok(n)) if n > 0) {
            self.activity.touch();
        }

        polled
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let polled = Pin::new(&mut self.io).poll_write_vectored(cx, bufs);

        if matches!(polled, Poll::Ready(Ok(n)) if n > 0) {
            self.activity.touch();
        }

        polled
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn upgraded_socket_holds_its_connection_slot() {
        use hyper_util::rt::TokioIo;
        use tokio::io::AsyncWriteExt;

        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let slot = slots.clone().acquire_owned().await.unwrap();
        let (mut client, server) = tokio::io::duplex(1024);
        let io = Watched::new(server, Activity::new(), slot);
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let service = hyper::service::service_fn(move |request| {
            tx.try_send(hyper::upgrade::on(request)).unwrap();
            async {
                http::Response::builder()
                    .status(101)
                    .header("connection", "upgrade")
                    .header("upgrade", "websocket")
                    .body(crate::http::body::empty())
            }
        });
        client
            .write_all(b"GET /ws HTTP/1.1\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n")
            .await
            .unwrap();
        hyper::server::conn::http1::Builder::new()
            .serve_connection(TokioIo::new(io), service)
            .with_upgrades()
            .await
            .unwrap();
        let upgraded = rx.recv().await.unwrap().await.unwrap();
        assert_eq!(slots.available_permits(), 0);
        drop(upgraded);
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn a_connection_is_idle_only_without_requests_or_bytes() {
        let activity = Activity::new();
        activity.touch();
        let limit = Duration::from_millis(150);

        let busy = activity.request();
        let waited = tokio::time::timeout(limit * 3, activity.idle(limit)).await;
        assert!(waited.is_err(), "idle while a request was being answered");

        drop(busy);
        let started = Instant::now();
        activity.idle(limit).await;
        assert!(started.elapsed() >= limit);
    }
}
