//! Log lines for the supervisor, which forwards them to Frigate's log.
//!
//! Each line is the level name, a space and the message.

use std::io::Write;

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

pub fn write(level: Level, message: &str) {
    // one message per line, so the supervisor can tell them apart
    let message = message.replace('\n', " ");
    let _ = writeln!(std::io::stderr().lock(), "{} {message}", level.name());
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
