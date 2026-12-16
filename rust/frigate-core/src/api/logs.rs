use std::sync::LazyLock;

use regex::Regex;

pub const STREAM_SERVER_LOG_MARKER: &str = " frigate.stream: ";

static ANSI_ESCAPE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*m").unwrap());
static S6_TIMESTAMP_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)  (.*)$").unwrap()
});
static RFC3339_PREFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})\S*\s+(.*)$").unwrap());

pub fn strip_ansi(text: &str) -> String {
    ANSI_ESCAPE.replace_all(text, "").into_owned()
}

pub fn service_lines(contents: &str, filter_stream: bool) -> String {
    let contents = strip_ansi(contents);
    if !filter_stream {
        return contents;
    }
    contents
        .split_inclusive('\n')
        .filter(|l| l.contains(STREAM_SERVER_LOG_MARKER))
        .collect()
}

fn py_index(i: i64, len: usize) -> usize {
    let len = len as i64;
    (if i < 0 { (len + i).max(0) } else { i.min(len) }) as usize
}

pub fn process_logs(
    contents: &str,
    frigate_service: bool,
    start: Option<i64>,
    end: Option<i64>,
) -> (usize, Vec<String>) {
    let mut log_lines: Vec<String> = Vec::new();
    let mut last_message: Option<String> = None;
    let mut previous_timestamp: Option<String> = None;
    let mut last_timestamp: Option<String> = None;
    let mut repeat_count = 0usize;

    let dedup = |ts: &Option<String>, n: usize| {
        format!(
            "{}  [LOGGING] Last message repeated {n} times",
            ts.as_deref().unwrap_or("None")
        )
    };

    for raw in contents.lines() {
        let mut clean_line = strip_ansi(raw).trim().to_string();
        if clean_line.is_empty() {
            continue;
        }

        let (timestamp, message_part) = if let Some(c) = S6_TIMESTAMP_PREFIX.captures(&clean_line) {
            let full = c[2].trim();
            let msg = match RFC3339_PREFIX.captures(full) {
                Some(r) if frigate_service => r[3].trim().to_string(),
                _ => full.to_string(),
            };
            (c[1].to_string(), msg)
        } else if let Some(r) = RFC3339_PREFIX.captures(&clean_line) {
            (format!("{} {}", &r[1], &r[2]), r[3].trim().to_string())
        } else {
            let ts = previous_timestamp.clone().unwrap_or_else(|| {
                jiff::Timestamp::now()
                    .strftime("%Y-%m-%d %H:%M:%S%.6f")
                    .to_string()
            });
            let msg = clean_line.clone();
            clean_line = format!("{ts}  {clean_line}");
            (ts, msg)
        };

        previous_timestamp = Some(timestamp.clone());
        if last_message.as_deref() == Some(message_part.as_str()) {
            repeat_count += 1;
            continue;
        }
        if repeat_count > 0 {
            log_lines.push(dedup(&last_timestamp, repeat_count));
            repeat_count = 0;
        }
        log_lines.push(clean_line);
        last_timestamp = Some(timestamp);
        last_message = Some(message_part);
    }
    if repeat_count > 0 {
        log_lines.push(dedup(&last_timestamp, repeat_count));
    }

    let total = log_lines.len();
    let s = start.map_or(0, |v| py_index(v, total));
    let e = end.map_or(total, |v| py_index(v, total));
    let lines = if s < e {
        log_lines[s..e].to_vec()
    } else {
        Vec::new()
    };
    (total, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_start_returns_tail() {
        let contents = (0..10)
            .map(|i| format!("2026-12-16 05:00:0{i}.000000000  line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let (total, lines) = process_logs(&contents, true, Some(-3), None);
        assert_eq!(total, 10);
        assert_eq!(lines.len(), 3);
        assert!(lines[2].ends_with("line 9"));
    }

    #[test]
    fn repeats_collapse() {
        let contents = "2026-12-16 05:00:00.1  same\n2026-12-16 05:00:01.1  same\n2026-12-16 05:00:02.1  same\n2026-12-16 05:00:03.1  other";
        let (_, lines) = process_logs(contents, true, None, None);
        assert_eq!(
            lines,
            vec![
                "2026-12-16 05:00:00.1  same",
                "2026-12-16 05:00:00.1  [LOGGING] Last message repeated 2 times",
                "2026-12-16 05:00:03.1  other",
            ]
        );
    }

    #[test]
    fn stream_filter_keeps_marked_lines() {
        let s = service_lines("a frigate.stream: x\nb frigate.core: y\n", true);
        assert_eq!(s, "a frigate.stream: x\n");
    }
}
