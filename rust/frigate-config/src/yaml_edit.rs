//! Config YAML editing, dotted-path flattening/merging, `.lock` file locking,
//! restricted restream source validation, comment/order/anchor-preserving YAML
//! patching, and rollback-safe `POST /config/save` & `PUT /config/set` helpers.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::Path;

use serde_json::{Map, Value};

use crate::migrations::write_config_atomic;
use crate::types::{FrigateConfig, REDACTED_CREDENTIAL_SENTINEL};

/// Split an escaped dotted path (`a.b\.c.0`) into segments (`["a", "b.c", "0"]`).
pub fn split_config_key_path(path: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut chars = path.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                cur.push(next);
            }
        } else if c == '.' {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    parts.push(cur);
    parts
}

/// Escape a single key segment for dotted-path encoding.
pub fn escape_key_segment(seg: &str) -> String {
    seg.replace('\\', "\\\\").replace('.', "\\.")
}

/// Flatten a nested JSON object into escaped dotted paths, dropping untouched
/// redacted credential sentinels and converting `null` to deletion sentinel `""`.
pub fn flatten_config_data(
    val: &Value,
    prefix: &str,
    out: &mut BTreeMap<String, Value>,
) -> Result<(), String> {
    match val {
        Value::Object(map) => {
            if map.is_empty() && !prefix.is_empty() {
                out.insert(prefix.to_string(), Value::Object(Map::new()));
                return Ok(());
            }
            for (k, v) in map {
                let seg = escape_key_segment(k);
                let next = if prefix.is_empty() {
                    seg
                } else {
                    format!("{prefix}.{seg}")
                };
                if v.is_object() {
                    flatten_config_data(v, &next, out)?;
                } else if v.as_str() == Some(REDACTED_CREDENTIAL_SENTINEL) {
                    // Drop untouched masked credential so original secret stays intact
                    continue;
                } else if v.is_null() {
                    out.insert(next, Value::String(String::new()));
                } else {
                    out.insert(next, v.clone());
                }
            }
            Ok(())
        }
        other => {
            if !prefix.is_empty() {
                out.insert(prefix.to_string(), other.clone());
            }
            Ok(())
        }
    }
}

/// Apply bulk dotted-path updates onto a mutable JSON/YAML `Value` tree.
pub fn apply_dotted_updates(
    root: &mut Value,
    replace_paths: &[String],
    updates: &BTreeMap<String, Value>,
) {
    if !root.is_object() {
        *root = Value::Object(Map::new());
    }
    for rp in replace_paths {
        let segs = split_config_key_path(rp);
        delete_at_path(root, &segs);
    }
    for (path, val) in updates {
        let segs = split_config_key_path(path);
        if val.as_str() == Some("") {
            delete_at_path(root, &segs);
        } else {
            set_at_path(root, &segs, val.clone());
        }
    }
}

fn delete_at_path(cur: &mut Value, segs: &[String]) {
    if segs.is_empty() {
        return;
    }
    if segs.len() == 1 {
        match cur {
            Value::Object(m) => {
                m.remove(&segs[0]);
            }
            Value::Array(arr) => {
                if let Ok(idx) = segs[0].parse::<usize>()
                    && idx < arr.len()
                {
                    arr.remove(idx);
                }
            }
            _ => {}
        }
        return;
    }
    match cur {
        Value::Object(m) => {
            if let Some(child) = m.get_mut(&segs[0]) {
                delete_at_path(child, &segs[1..]);
            }
        }
        Value::Array(arr) => {
            if let Ok(idx) = segs[0].parse::<usize>()
                && let Some(child) = arr.get_mut(idx)
            {
                delete_at_path(child, &segs[1..]);
            }
        }
        _ => {}
    }
}

fn set_at_path(cur: &mut Value, segs: &[String], val: Value) {
    if segs.is_empty() {
        return;
    }
    if segs.len() == 1 {
        if let Value::Object(m) = cur {
            if let (Some(Value::Object(existing)), Value::Object(incoming)) =
                (m.get_mut(&segs[0]), &val)
            {
                for (k, v) in incoming {
                    existing.insert(k.clone(), v.clone());
                }
            } else {
                m.insert(segs[0].clone(), val);
            }
        } else if let Value::Array(arr) = cur
            && let Ok(idx) = segs[0].parse::<usize>()
        {
            while arr.len() <= idx {
                arr.push(Value::Object(Map::new()));
            }
            arr[idx] = val;
        }
        return;
    }

    let next_is_index = segs[1].parse::<usize>().is_ok();
    match cur {
        Value::Object(m) => {
            let entry = m.entry(segs[0].clone()).or_insert_with(|| {
                if next_is_index {
                    Value::Array(Vec::new())
                } else {
                    Value::Object(Map::new())
                }
            });
            set_at_path(entry, &segs[1..], val);
        }
        Value::Array(arr) => {
            if let Ok(idx) = segs[0].parse::<usize>() {
                while arr.len() <= idx {
                    arr.push(Value::Object(Map::new()));
                }
                set_at_path(&mut arr[idx], &segs[1..], val);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Comment-, key-order-, and anchor-preserving surgical YAML patcher
// ---------------------------------------------------------------------------

struct ParsedKeyLine {
    indent: usize,
    key: String,
    raw_key: String,
    /// Value portion after `:` (excluding inline comment), trimmed.
    value_part: String,
    /// Trailing inline comment including preceding spaces (e.g. `"  # note"`).
    inline_comment: String,
}

fn line_indent(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

fn is_trivia_line(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.is_empty() || trimmed.starts_with('#')
}

/// Split a YAML value tail into `(value_trimmed, inline_comment_with_leading_ws)`.
fn split_inline_comment(tail: &str) -> (&str, &str) {
    let bytes = tail.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if in_double {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
        } else {
            match b {
                b'\'' => in_single = true,
                b'"' => in_double = true,
                b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => {
                    let mut ws_start = i;
                    while ws_start > 0 && bytes[ws_start - 1].is_ascii_whitespace() {
                        ws_start -= 1;
                    }
                    return (tail[..ws_start].trim(), &tail[ws_start..]);
                }
                _ => {}
            }
        }
        i += 1;
    }
    (tail.trim(), "")
}

/// Parse a YAML block mapping key line if it is one.
fn parse_key_line(line: &str) -> Option<ParsedKeyLine> {
    if is_trivia_line(line) {
        return None;
    }
    let indent = line_indent(line);
    let rest = &line[indent..];
    if rest.starts_with("- ") || rest == "-" || rest.starts_with("---") || rest.starts_with("...") {
        return None;
    }

    let (key, raw_key, after_colon) = if let Some(stripped) = rest.strip_prefix('"') {
        let mut escaped = false;
        let mut end = None;
        for (idx, ch) in stripped.char_indices() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                end = Some(idx);
                break;
            }
        }
        let end_idx = end?;
        let raw_token = &rest[..end_idx + 2];
        let after_quote = rest[end_idx + 2..].trim_start();
        let after_colon = after_quote.strip_prefix(':')?;
        if !after_colon.is_empty() && !after_colon.starts_with(char::is_whitespace) {
            return None;
        }
        let decoded: String = serde_json::from_str(raw_token).ok()?;
        (decoded, raw_token.to_string(), after_colon)
    } else if let Some(stripped) = rest.strip_prefix('\'') {
        let bytes = stripped.as_bytes();
        let mut i = 0;
        let mut decoded = String::new();
        let mut end = None;
        while i < bytes.len() {
            if bytes[i] == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    decoded.push('\'');
                    i += 2;
                    continue;
                }
                end = Some(i);
                break;
            }
            decoded.push(bytes[i] as char);
            i += 1;
        }
        let end_idx = end?;
        let raw_token = &rest[..end_idx + 2];
        let after_quote = rest[end_idx + 2..].trim_start();
        let after_colon = after_quote.strip_prefix(':')?;
        if !after_colon.is_empty() && !after_colon.starts_with(char::is_whitespace) {
            return None;
        }
        (decoded, raw_token.to_string(), after_colon)
    } else {
        // Plain key: find first ':' followed by EOL or whitespace
        let bytes = rest.as_bytes();
        let mut colon_pos = None;
        for i in 0..bytes.len() {
            if bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
                colon_pos = Some(i);
                break;
            }
        }
        let pos = colon_pos?;
        let key_str = rest[..pos].trim_end();
        if key_str.is_empty() || key_str.contains('#') {
            return None;
        }
        (key_str.to_string(), key_str.to_string(), &rest[pos + 1..])
    };

    let (val_part, comment) = split_inline_comment(after_colon);
    Some(ParsedKeyLine {
        indent,
        key,
        raw_key,
        value_part: val_part.to_string(),
        inline_comment: comment.to_string(),
    })
}

/// Find the exclusive end line of a block starting at `start_line` with `key_indent`.
/// Does not swallow trailing blank/comment lines that belong to following siblings.
fn find_block_end(lines: &[String], start_line: usize, key_indent: usize) -> usize {
    let mut end = start_line + 1;
    let mut last_content = start_line + 1;
    while end < lines.len() {
        let line = &lines[end];
        if is_trivia_line(line) {
            end += 1;
            continue;
        }
        if line_indent(line) <= key_indent {
            break;
        }
        end += 1;
        last_content = end;
    }
    last_content
}

/// Find the child mapping entry with `key` inside `lines[block_start..block_end]`
/// at the mapping's direct child indentation level.
fn find_child_key(
    lines: &[String],
    block_start: usize,
    block_end: usize,
    parent_indent: Option<usize>,
    target_key: &str,
) -> Option<(usize, usize, ParsedKeyLine)> {
    let mut child_indent: Option<usize> = None;
    let mut i = block_start;
    while i < block_end {
        let line = &lines[i];
        if is_trivia_line(line) {
            i += 1;
            continue;
        }
        let ind = line_indent(line);
        if let Some(p_ind) = parent_indent
            && ind <= p_ind
        {
            break;
        }
        let target_ind = *child_indent.get_or_insert(ind);
        if ind == target_ind {
            if let Some(parsed) = parse_key_line(line) {
                let entry_end = find_block_end(lines, i, ind);
                if parsed.key == target_key {
                    return Some((i, entry_end, parsed));
                }
                i = entry_end;
                continue;
            }
            // Sequence item or non-mapping content at child level
            let entry_end = find_block_end(lines, i, ind);
            i = entry_end;
            continue;
        }
        i += 1;
    }
    None
}

/// Determine child indentation inside a parent block (defaults to `parent_indent + 2`).
fn detect_child_indent(
    lines: &[String],
    block_start: usize,
    block_end: usize,
    parent_indent: Option<usize>,
) -> usize {
    let fallback = parent_indent.map_or(0, |p| p + 2);
    for line in &lines[block_start..block_end] {
        if is_trivia_line(line) {
            continue;
        }
        let ind = line_indent(line);
        if parent_indent.is_none_or(|p| ind > p) {
            return ind;
        }
    }
    fallback
}

/// Find insertion index at the end of a parent block (just after its last non-trivia line).
fn find_insert_pos(
    lines: &[String],
    block_start: usize,
    block_end: usize,
    parent_indent: Option<usize>,
) -> usize {
    let mut last = block_start;
    for (offset, line) in lines[block_start..block_end].iter().enumerate() {
        if is_trivia_line(line) {
            continue;
        }
        let ind = line_indent(line);
        if parent_indent.is_some_and(|p| ind <= p) {
            break;
        }
        last = block_start + offset + 1;
    }
    last
}

fn format_yaml_key(key: &str) -> String {
    let needs_quote = key.is_empty()
        || key.starts_with(' ')
        || key.ends_with(' ')
        || matches!(
            key.to_ascii_lowercase().as_str(),
            "true" | "false" | "yes" | "no" | "on" | "off" | "null" | "~"
        )
        || key.bytes().any(|b| {
            matches!(
                b,
                b':' | b'#'
                    | b'{'
                    | b'}'
                    | b'['
                    | b']'
                    | b','
                    | b'&'
                    | b'*'
                    | b'!'
                    | b'|'
                    | b'>'
                    | b'\''
                    | b'"'
                    | b'%'
                    | b'@'
                    | b'`'
                    | b'\n'
                    | b'\r'
                    | b'\t'
            )
        });
    if needs_quote {
        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""))
    } else {
        key.to_string()
    }
}

fn format_yaml_scalar(val: &Value) -> Option<String> {
    match val {
        Value::Null => Some("null".to_string()),
        Value::Bool(b) => Some(if *b { "true" } else { "false" }.to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) => {
            if s.contains('\n') || s.contains('\r') {
                return None;
            }
            let rendered = serde_saphyr::to_string(val).ok()?;
            let trimmed = rendered.trim();
            if trimmed.contains('\n') {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Value::Array(a) if a.is_empty() => Some("[]".to_string()),
        Value::Object(m) if m.is_empty() => Some("{}".to_string()),
        _ => None,
    }
}

/// Render a `key: val` entry at `indent` spaces (optionally keeping `inline_comment`).
fn render_entry_lines(key: &str, val: &Value, indent: usize, inline_comment: &str) -> Vec<String> {
    let pad = " ".repeat(indent);
    let fk = format_yaml_key(key);
    if let Some(scalar) = format_yaml_scalar(val) {
        return vec![format!("{pad}{fk}: {scalar}{inline_comment}")];
    }

    let mut out = vec![format!("{pad}{fk}:{inline_comment}")];
    if let Ok(yaml_str) = serde_saphyr::to_string(val) {
        let child_pad = " ".repeat(indent + 2);
        for line in yaml_str.lines() {
            if line.trim().is_empty() {
                out.push(String::new());
            } else {
                out.push(format!("{child_pad}{line}"));
            }
        }
    }
    out
}

/// Build nested `segs[0]:\n  segs[1]: ...` lines at `indent`.
fn render_nested_lines(segs: &[String], val: &Value, indent: usize) -> Vec<String> {
    if segs.len() == 1 {
        return render_entry_lines(&segs[0], val, indent, "");
    }
    let pad = " ".repeat(indent);
    let fk = format_yaml_key(&segs[0]);
    let mut out = vec![format!("{pad}{fk}:")];
    out.extend(render_nested_lines(&segs[1..], val, indent + 2));
    out
}

fn is_empty_flow_mapping(value_part: &str) -> bool {
    value_part.trim() == "{}"
}

fn is_block_mapping_header(
    lines: &[String],
    line_idx: usize,
    entry_end: usize,
    parsed: &ParsedKeyLine,
) -> bool {
    if parsed.value_part.is_empty() {
        // Check that children (if any) are mapping entries, not a sequence
        for line in &lines[line_idx + 1..entry_end] {
            if is_trivia_line(line) {
                continue;
            }
            let trimmed = line.trim_start();
            return !(trimmed.starts_with("- ") || trimmed == "-");
        }
        return true;
    }
    false
}

/// Rewrite a single enclosing key's block by parsing just that entry, applying the
/// sub-path update with `apply_dotted_updates`, and splicing the result back in.
fn patch_single_entry_subtree(
    lines: &mut Vec<String>,
    entry_start: usize,
    entry_end: usize,
    parsed: &ParsedKeyLine,
    remaining_segs: &[String],
    val: Option<&Value>,
) -> Result<(), String> {
    let snippet: String = lines[entry_start..entry_end]
        .iter()
        .map(|l| {
            if l.len() >= parsed.indent && l.as_bytes()[..parsed.indent].iter().all(|&b| b == b' ')
            {
                &l[parsed.indent..]
            } else {
                l.as_str()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut sub_doc: Value = serde_saphyr::from_str(&snippet)
        .map_err(|e| format!("Failed parsing YAML subtree for '{}': {e}", parsed.key))?;
    let mut full_segs = Vec::with_capacity(1 + remaining_segs.len());
    full_segs.push(parsed.key.clone());
    full_segs.extend(remaining_segs.iter().cloned());

    match val {
        None => delete_at_path(&mut sub_doc, &full_segs),
        Some(v) => set_at_path(&mut sub_doc, &full_segs, v.clone()),
    }

    let replacement = if let Some(entry_val) = sub_doc.as_object().and_then(|m| m.get(&parsed.key))
    {
        render_entry_lines(
            &parsed.key,
            entry_val,
            parsed.indent,
            &parsed.inline_comment,
        )
    } else {
        Vec::new()
    };
    lines.splice(entry_start..entry_end, replacement);
    Ok(())
}

fn patch_delete_path(
    lines: &mut Vec<String>,
    block_start: usize,
    block_end: usize,
    parent_indent: Option<usize>,
    segs: &[String],
) -> Result<(), String> {
    if segs.is_empty() {
        return Ok(());
    }
    let Some((entry_start, entry_end, parsed)) =
        find_child_key(lines, block_start, block_end, parent_indent, &segs[0])
    else {
        return Ok(());
    };

    if segs.len() == 1 {
        lines.splice(entry_start..entry_end, std::iter::empty());
        return Ok(());
    }

    if is_block_mapping_header(lines, entry_start, entry_end, &parsed) {
        patch_delete_path(
            lines,
            entry_start + 1,
            entry_end,
            Some(parsed.indent),
            &segs[1..],
        )
    } else {
        patch_single_entry_subtree(lines, entry_start, entry_end, &parsed, &segs[1..], None)
    }
}

fn patch_set_path(
    lines: &mut Vec<String>,
    block_start: usize,
    block_end: usize,
    parent_indent: Option<usize>,
    segs: &[String],
    val: &Value,
) -> Result<(), String> {
    if segs.is_empty() {
        return Ok(());
    }

    let existing = find_child_key(lines, block_start, block_end, parent_indent, &segs[0]);

    match existing {
        None => {
            // Key does not exist in this block yet: insert at end of parent block
            let child_indent = detect_child_indent(lines, block_start, block_end, parent_indent);
            let insert_at = find_insert_pos(lines, block_start, block_end, parent_indent);
            let new_lines = if segs.len() >= 2 && segs[1].parse::<usize>().is_ok() {
                let mut temp = Value::Object(Map::new());
                set_at_path(&mut temp, segs, val.clone());
                if let Some(v) = temp.get(&segs[0]) {
                    render_entry_lines(&segs[0], v, child_indent, "")
                } else {
                    Vec::new()
                }
            } else {
                render_nested_lines(segs, val, child_indent)
            };
            lines.splice(insert_at..insert_at, new_lines);
            Ok(())
        }
        Some((entry_start, entry_end, parsed)) => {
            if segs.len() == 1 {
                // Leaf target matched
                if let Value::Object(incoming) = val
                    && !incoming.is_empty()
                    && (is_block_mapping_header(lines, entry_start, entry_end, &parsed)
                        || is_empty_flow_mapping(&parsed.value_part))
                {
                    // Merge into existing mapping to keep sibling keys/comments intact
                    if is_empty_flow_mapping(&parsed.value_part) {
                        let pad = " ".repeat(parsed.indent);
                        lines[entry_start] =
                            format!("{pad}{}:{}", parsed.raw_key, parsed.inline_comment);
                    }
                    for (k, v) in incoming {
                        let cur_end = find_block_end(lines, entry_start, parsed.indent);
                        patch_set_path(
                            lines,
                            entry_start + 1,
                            cur_end,
                            Some(parsed.indent),
                            std::slice::from_ref(k),
                            v,
                        )?;
                    }
                    return Ok(());
                }

                // Preserve anchor prefix (e.g. `&my_anchor `) if replacing scalar in place
                let anchor_prefix = if parsed.value_part.starts_with('&') {
                    parsed
                        .value_part
                        .split_whitespace()
                        .next()
                        .map(|a| format!("{a} "))
                        .unwrap_or_default()
                } else {
                    String::new()
                };

                if let Some(scalar) = format_yaml_scalar(val) {
                    let pad = " ".repeat(parsed.indent);
                    let new_line = format!(
                        "{pad}{}: {anchor_prefix}{scalar}{}",
                        parsed.raw_key, parsed.inline_comment
                    );
                    lines.splice(entry_start..entry_end, std::iter::once(new_line));
                } else {
                    let replacement =
                        render_entry_lines(&parsed.key, val, parsed.indent, &parsed.inline_comment);
                    lines.splice(entry_start..entry_end, replacement);
                }
                Ok(())
            } else {
                // Intermediate segment matched
                let next_is_index = segs[1].parse::<usize>().is_ok();
                if next_is_index {
                    return patch_single_entry_subtree(
                        lines,
                        entry_start,
                        entry_end,
                        &parsed,
                        &segs[1..],
                        Some(val),
                    );
                }

                if is_empty_flow_mapping(&parsed.value_part) {
                    let pad = " ".repeat(parsed.indent);
                    lines[entry_start] =
                        format!("{pad}{}:{}", parsed.raw_key, parsed.inline_comment);
                    let new_lines = render_nested_lines(&segs[1..], val, parsed.indent + 2);
                    lines.splice(entry_start + 1..entry_end, new_lines);
                    return Ok(());
                }

                if is_block_mapping_header(lines, entry_start, entry_end, &parsed) {
                    patch_set_path(
                        lines,
                        entry_start + 1,
                        entry_end,
                        Some(parsed.indent),
                        &segs[1..],
                        val,
                    )
                } else {
                    patch_single_entry_subtree(
                        lines,
                        entry_start,
                        entry_end,
                        &parsed,
                        &segs[1..],
                        Some(val),
                    )
                }
            }
        }
    }
}

/// Surgically apply dotted-path updates to raw YAML text while preserving
/// comments, blank lines, key ordering, and untouched YAML anchors/aliases.
pub fn patch_yaml_text(
    old_raw: &str,
    replace_paths: &[String],
    updates: &BTreeMap<String, Value>,
) -> Result<String, String> {
    if old_raw.trim().is_empty() {
        let mut doc = Value::Object(Map::new());
        apply_dotted_updates(&mut doc, replace_paths, updates);
        return serde_saphyr::to_string(&doc)
            .map_err(|e| format!("Failed serializing updated YAML: {e}"));
    }

    // If the root document is a flow mapping (`{...}`), fall back to value round-trip.
    let first_non_trivia = old_raw.lines().find(|l| !is_trivia_line(l)).unwrap_or("");
    if first_non_trivia.trim_start().starts_with('{') {
        let mut doc: Value = serde_saphyr::from_str(old_raw)
            .map_err(|e| format!("Failed reading existing YAML: {e}"))?;
        apply_dotted_updates(&mut doc, replace_paths, updates);
        return serde_saphyr::to_string(&doc)
            .map_err(|e| format!("Failed serializing updated YAML: {e}"));
    }

    let trailing_newline = old_raw.ends_with('\n');
    let mut lines: Vec<String> = old_raw
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();

    for rp in replace_paths {
        let segs = split_config_key_path(rp);
        let end = lines.len();
        patch_delete_path(&mut lines, 0, end, None, &segs)?;
    }

    for (path, val) in updates {
        let segs = split_config_key_path(path);
        let end = lines.len();
        if val.as_str() == Some("") {
            patch_delete_path(&mut lines, 0, end, None, &segs)?;
        } else {
            patch_set_path(&mut lines, 0, end, None, &segs, val)?;
        }
    }

    let mut out = lines.join("\n");
    if trailing_newline || !out.is_empty() {
        out.push('\n');
    }

    // Verify patched YAML is syntactically valid before returning
    let _: Value = serde_saphyr::from_str(&out)
        .map_err(|e| format!("Patched YAML failed syntax check: {e}"))?;
    Ok(out)
}

/// Reject newly added restricted restream sources (`exec:`, `echo:`, `ffmpeg:`)
/// when comparing `old_yaml` against `new_yaml`.
pub fn check_restricted_restream(old_raw: &str, new_raw: &str) -> Result<(), String> {
    let old_val: Value = serde_saphyr::from_str(old_raw).unwrap_or(Value::Null);
    let new_val: Value =
        serde_saphyr::from_str(new_raw).map_err(|e| format!("Invalid YAML: {e}"))?;

    let extract_sources = |v: &Value| -> BTreeMap<String, Vec<String>> {
        let mut out = BTreeMap::new();
        let streams = v
            .get("restream")
            .or_else(|| v.get("go2rtc"))
            .and_then(|r| r.get("streams"))
            .and_then(Value::as_object);
        if let Some(map) = streams {
            for (name, sv) in map {
                let list = match sv {
                    Value::String(s) => vec![s.clone()],
                    Value::Array(a) => a
                        .iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                    _ => Vec::new(),
                };
                out.insert(name.clone(), list);
            }
        }
        out
    };

    let old_sources = extract_sources(&old_val);
    let new_sources = extract_sources(&new_val);

    for (name, srcs) in new_sources {
        let old_set = old_sources.get(&name);
        for s in srcs {
            let lc = s.trim().to_ascii_lowercase();
            let restricted =
                lc.starts_with("exec:") || lc.starts_with("echo:") || lc.contains("ffmpeg:");
            if restricted && !old_set.is_some_and(|os| os.iter().any(|x| x == &s)) {
                return Err(format!(
                    "Restricted restream source is not allowed via API in stream '{name}'"
                ));
            }
        }
    }
    Ok(())
}

/// Acquire an exclusive advisory lock on `<config_file>.lock` and run `f`.
pub fn with_config_lock<T>(
    config_file: &Path,
    f: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let lock_path = config_file.with_extension("yml.lock");
    if let Some(parent) = lock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("Failed opening config lock {}: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("Failed acquiring config lock: {e}"))?;
    let res = f();
    let _ = file.unlock();
    res
}

/// Validate and save raw YAML (`POST /config/save`).
pub fn save_raw_config(config_file: &Path, new_raw: &str) -> Result<FrigateConfig, String> {
    if new_raw.trim().is_empty() {
        return Err("Config body cannot be empty".to_string());
    }
    let parsed = FrigateConfig::parse_yaml(new_raw)?;
    let old_raw = std::fs::read_to_string(config_file).unwrap_or_default();
    check_restricted_restream(&old_raw, new_raw)?;
    with_config_lock(config_file, || write_config_atomic(config_file, new_raw))?;
    Ok(parsed)
}

/// Apply locked dotted-path updates (`PUT /config/set`) while preserving YAML
/// comments, key ordering, and anchors, with automatic rollback if validation
/// or restricted-restream checks fail.
pub fn update_config_file(
    config_file: &Path,
    replace_paths: &[String],
    updates: &BTreeMap<String, Value>,
) -> Result<FrigateConfig, String> {
    with_config_lock(config_file, || {
        let old_raw = std::fs::read_to_string(config_file).unwrap_or_default();
        let new_raw = patch_yaml_text(&old_raw, replace_paths, updates)?;
        check_restricted_restream(&old_raw, &new_raw)?;
        let validated = FrigateConfig::parse_yaml(&new_raw)?;
        write_config_atomic(config_file, &new_raw)?;
        Ok(validated)
    })
}

/// Remove a camera from the YAML config file (`DELETE /cameras/{camera_name}`).
pub fn delete_camera_from_config(
    config_file: &Path,
    camera_name: &str,
) -> Result<FrigateConfig, String> {
    let mut updates = BTreeMap::new();
    updates.insert(
        format!("cameras.{}", escape_key_segment(camera_name)),
        Value::String(String::new()),
    );
    update_config_file(config_file, &[], &updates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotted_path_escape_and_bulk_update_roundtrip() {
        assert_eq!(
            split_config_key_path(r"cameras.front\.door.detect.fps"),
            vec!["cameras", "front.door", "detect", "fps"]
        );
        let mut doc = serde_json::json!({
            "cameras": {
                "front": { "detect": { "fps": 5 } }
            }
        });
        let mut updates = BTreeMap::new();
        updates.insert(
            "cameras.front.detect.fps".to_string(),
            serde_json::json!(10),
        );
        apply_dotted_updates(&mut doc, &[], &updates);
        assert_eq!(
            doc["cameras"]["front"]["detect"]["fps"],
            serde_json::json!(10)
        );
    }

    #[test]
    fn patch_yaml_preserves_comments_order_and_anchors() {
        let original = "\
# Main Frigate configuration
mqtt:
  enabled: false # disabled for now

# Shared defaults anchor
x-defaults: &cam_defaults
  enabled: true

cameras:
  zebra:
    <<: *cam_defaults
    detect:
      fps: 5 # tune carefully
  alpha:
    detect:
      fps: 3

version: 0.19-0
";
        let mut updates = BTreeMap::new();
        updates.insert(
            "cameras.zebra.detect.fps".to_string(),
            serde_json::json!(10),
        );
        updates.insert(
            "cameras.alpha.record.enabled".to_string(),
            serde_json::json!(true),
        );

        let patched = patch_yaml_text(original, &[], &updates).unwrap();

        // Comments preserved
        assert!(patched.contains("# Main Frigate configuration"));
        assert!(patched.contains("# disabled for now"));
        assert!(patched.contains("# Shared defaults anchor"));
        assert!(patched.contains("fps: 10 # tune carefully"));

        // Anchors and aliases preserved verbatim
        assert!(patched.contains("x-defaults: &cam_defaults"));
        assert!(patched.contains("<<: *cam_defaults"));

        // Original key order preserved (mqtt before cameras, zebra before alpha, version at end)
        let mqtt_pos = patched.find("mqtt:").unwrap();
        let cams_pos = patched.find("cameras:").unwrap();
        let zebra_pos = patched.find("zebra:").unwrap();
        let alpha_pos = patched.find("alpha:").unwrap();
        let ver_pos = patched.find("version:").unwrap();
        assert!(mqtt_pos < cams_pos);
        assert!(zebra_pos < alpha_pos);
        assert!(alpha_pos < ver_pos);

        // Resulting YAML parses cleanly with updated values
        let cfg = FrigateConfig::parse_yaml(&patched).unwrap();
        assert_eq!(cfg.cameras["zebra"].detect.fps, 10);
        assert!(cfg.cameras["alpha"].record.enabled);
    }

    #[test]
    fn patch_yaml_expands_empty_flow_cameras_and_deletes_cleanly() {
        let original = "mqtt:\n  enabled: false\ncameras: {} # empty\n";
        let mut updates = BTreeMap::new();
        updates.insert("cameras.front.detect.fps".to_string(), serde_json::json!(7));
        let added = patch_yaml_text(original, &[], &updates).unwrap();
        assert!(added.contains("cameras: # empty"));
        let cfg = FrigateConfig::parse_yaml(&added).unwrap();
        assert_eq!(cfg.cameras["front"].detect.fps, 7);

        let mut del = BTreeMap::new();
        del.insert("cameras.front".to_string(), serde_json::json!(""));
        let removed = patch_yaml_text(&added, &[], &del).unwrap();
        assert!(removed.contains("cameras: # empty"));
        assert!(!removed.contains("front:"));
    }
}
