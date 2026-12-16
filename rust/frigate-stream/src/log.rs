//! Log lines. A camera session writes the level name, a space and the
//! message for its supervisor, which forwards them to Frigate's log. The HTTP
//! server writes Frigate's own layout: `<rfc3339 time> <LEVEL> <logger>: <message>`.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

static DEBUG: AtomicBool = AtomicBool::new(false);
static FRIGATE_LAYOUT: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
}

impl Level {
    fn name(self) -> &'static str {
        match self {
            Level::Debug => "DEBUG",
            Level::Info => "INFO",
            Level::Warning => "WARNING",
            Level::Error => "ERROR",
        }
    }
}

pub fn use_frigate_layout() {
    FRIGATE_LAYOUT.store(true, Ordering::Relaxed);
}

fn color_enabled() -> bool {
    std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && !matches!(
            std::env::var("FRIGATE_LOG_COLOR")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no"
        )
}

pub fn frigate_line(level: Level, logger: &str, message: &str, color: bool) -> String {
    let timestamp = jiff::ZonedDateTime::now()
        .strftime("%Y-%m-%dT%H:%M:%S%.6f%:z")
        .to_string();
    let (name, code) = match level {
        Level::Debug => ("DEBUG", "34"),
        Level::Info => ("INFO", "32"),
        Level::Warning => ("WARN", "33"),
        Level::Error => ("ERROR", "31"),
    };
    let paint = |code: &str, text: &str| {
        if color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    };
    format!(
        "{} {} {} {message}",
        paint("2", &timestamp),
        paint(code, &format!("{name:>5}")),
        paint("2", &format!("{logger}:")),
    )
}

pub fn access(message: &str) {
    let line = frigate_line(Level::Info, "frigate.http.access", message, color_enabled());
    let _ = writeln!(std::io::stdout().lock(), "{line}");
}

pub fn set_debug(enabled: bool) {
    DEBUG.store(enabled, Ordering::Relaxed);
}

pub fn debug_enabled() -> bool {
    DEBUG.load(Ordering::Relaxed)
}

pub fn write(level: Level, message: &str) {
    if level == Level::Debug && !debug_enabled() {
        return;
    }

    // one message per line, so the supervisor can tell them apart
    let message = message.replace('\n', " ");
    if FRIGATE_LAYOUT.load(Ordering::Relaxed) {
        let line = frigate_line(level, "frigate.http", &message, color_enabled());
        let _ = writeln!(std::io::stderr().lock(), "{line}");
    } else {
        let _ = writeln!(std::io::stderr().lock(), "{} {message}", level.name());
    }
}

/// A structured line for Frigate rather than its log: a kind that is no
/// level name, a space and one line of JSON.
pub fn report(kind: &str, json: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{kind} {json}");
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)+) => {
        if $crate::log::debug_enabled() {
            $crate::log::write($crate::log::Level::Debug, &format!($($arg)+))
        }
    };
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)+) => { $crate::log::write($crate::log::Level::Info, &format!($($arg)+)) };
}

#[macro_export]
macro_rules! warning {
    ($($arg:tt)+) => { $crate::log::write($crate::log::Level::Warning, &format!($($arg)+)) };
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)+) => { $crate::log::write($crate::log::Level::Error, &format!($($arg)+)) };
}
