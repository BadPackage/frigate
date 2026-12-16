//! Log lines in tracing-subscriber's default layout, which the log API and the
//! web Logs page parse: `<rfc3339 time> <LEVEL> <logger>: <message>`.

use std::io::Write;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warning,
    Error,
}

impl Level {
    fn name_and_color(self) -> (&'static str, &'static str) {
        match self {
            Level::Debug => ("DEBUG", "34"),
            Level::Info => ("INFO", "32"),
            Level::Warning => ("WARN", "33"),
            Level::Error => ("ERROR", "31"),
        }
    }
}

static COLOR: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && !matches!(
            std::env::var("FRIGATE_LOG_COLOR")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no"
        )
});

static DEBUG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("FRIGATE_CORE_DEBUG").is_some());

pub fn debug_enabled() -> bool {
    *DEBUG
}

pub fn logger_name(module: &str) -> String {
    module
        .replacen("frigate_core", "frigate.core", 1)
        .replace("::", ".")
}

pub fn format_line(level: Level, logger: &str, message: &str, color: bool) -> String {
    let timestamp = jiff::ZonedDateTime::now()
        .strftime("%Y-%m-%dT%H:%M:%S%.6f%:z")
        .to_string();
    let (name, code) = level.name_and_color();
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

pub fn write(level: Level, logger: &str, message: &str) {
    let line = format_line(level, logger, message, *COLOR);
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

#[macro_export]
macro_rules! log_at {
    ($level:ident, target: $target:expr, $($arg:tt)*) => {
        $crate::log::write($crate::log::Level::$level, $target, &format!($($arg)*))
    };
    ($level:ident, $($arg:tt)*) => {
        $crate::log::write(
            $crate::log::Level::$level,
            &$crate::log::logger_name(module_path!()),
            &format!($($arg)*),
        )
    };
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::log_at!(Info, $($arg)*) };
}

#[macro_export]
macro_rules! warning {
    ($($arg:tt)*) => { $crate::log_at!(Warning, $($arg)*) };
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)*) => { $crate::log_at!(Error, $($arg)*) };
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => {
        if $crate::log::debug_enabled() {
            $crate::log_at!(Debug, $($arg)*)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_matches_tracing_layout() {
        let line = format_line(Level::Warning, "frigate.stream", "hello", false);
        let re = regex::Regex::new(
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}[+-]\d{2}:\d{2}  WARN frigate\.stream: hello$",
        )
        .unwrap();
        assert!(re.is_match(&line), "{line}");
        assert_eq!(
            logger_name("frigate_core::api::logs"),
            "frigate.core.api.logs"
        );
    }

    #[test]
    fn colored_line_strips_to_plain() {
        let line = format_line(Level::Info, "frigate.core", "x", true);
        let plain = crate::api::logs::strip_ansi(&line);
        assert!(plain.ends_with("  INFO frigate.core: x"), "{plain}");
    }
}
