//! Simple structured stderr logging (`LEVEL message\n`) matching
//! `frigate-detector` and `frigate-stream` for s6 log pipelines.

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => {{
        eprintln!("INFO {}", format_args!($($arg)*));
    }};
}

#[macro_export]
macro_rules! warning {
    ($($arg:tt)*) => {{
        eprintln!("WARNING {}", format_args!($($arg)*));
    }};
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)*) => {{
        eprintln!("ERROR {}", format_args!($($arg)*));
    }};
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)*) => {{
        if std::env::var_os("FRIGATE_CORE_DEBUG").is_some() {
            eprintln!("DEBUG {}", format_args!($($arg)*));
        }
    }};
}
