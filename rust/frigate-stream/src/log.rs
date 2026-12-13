//! Log lines for the supervisor, which forwards them to Frigate's log.
//!
//! Each line is the level name, a space and the message.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

static DEBUG: AtomicBool = AtomicBool::new(false);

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
    let _ = writeln!(std::io::stderr().lock(), "{} {message}", level.name());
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
