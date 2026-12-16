//! Native Rust Chat & VLM monitor endpoints (`frigate/api/chat.py`, 6 routes).

use std::collections::{HashMap, HashSet};

use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::genai::{VlmWatchJob, default_chat_tool_definitions};

use super::auth::{get_current_user, random_hex, require_camera_access, require_role};
use super::state::{ApiState, json_error, now_ts};

pub fn router() -> Router<ApiState> {
    Router::new()
        .route("/chat/tools", get(get_chat_tools))
        .route("/chat/execute", post(execute_chat_tool))
        .route("/chat/completion", post(chat_completion))
        .route(
            "/vlm/monitor",
            get(get_vlm_monitor)
                .post(start_vlm_monitor)
                .delete(stop_vlm_monitor),
        )
}

async fn get_chat_tools(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    Json(json!({ "tools": default_chat_tool_definitions() })).into_response()
}

#[derive(Deserialize)]
struct ExecuteToolBody {
    tool_name: String,
    #[serde(default)]
    arguments: Value,
}

fn execute_tool_inner(state: &ApiState, tool_name: &str, args: &Value) -> Result<Value, String> {
    match tool_name {
        "search_objects" => {
            let db = state
                .bookkeeping
                .db()
                .ok_or_else(|| "Database unavailable".to_string())?;
            let limit = args
                .get("limit")
                .and_then(Value::as_i64)
                .unwrap_or(20)
                .clamp(1, 100);
            let after = args.get("after").and_then(Value::as_f64);
            let before = args.get("before").and_then(Value::as_f64);
            let cameras: Vec<String> = args
                .get("cameras")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let labels: Vec<String> = args
                .get("labels")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();

            let rows = db
                .query(|conn| {
                    let mut clauses = vec!["1=1".to_string()];
                    let mut vals: Vec<rusqlite::types::Value> = Vec::new();
                    if !cameras.is_empty() {
                        let ph = vec!["?"; cameras.len()].join(",");
                        clauses.push(format!("camera IN ({ph})"));
                        for c in &cameras {
                            vals.push(rusqlite::types::Value::Text(c.clone()));
                        }
                    }
                    if !labels.is_empty() {
                        let ph = vec!["?"; labels.len()].join(",");
                        clauses.push(format!("label IN ({ph})"));
                        for l in &labels {
                            vals.push(rusqlite::types::Value::Text(l.clone()));
                        }
                    }
                    if let Some(a) = after {
                        clauses.push("start_time >= ?".to_string());
                        vals.push(rusqlite::types::Value::Real(a));
                    }
                    if let Some(b) = before {
                        clauses.push("start_time <= ?".to_string());
                        vals.push(rusqlite::types::Value::Real(b));
                    }
                    vals.push(rusqlite::types::Value::Integer(limit));
                    let sql = format!(
                        "SELECT id, camera, label, sub_label, start_time, end_time, top_score
                         FROM event WHERE {} ORDER BY start_time DESC LIMIT ?",
                        clauses.join(" AND ")
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mapped = stmt.query_map(rusqlite::params_from_iter(vals), |r| {
                        Ok(json!({
                            "id": r.get::<_, String>(0)?,
                            "camera": r.get::<_, String>(1)?,
                            "label": r.get::<_, String>(2)?,
                            "sub_label": r.get::<_, Option<String>>(3)?,
                            "start_time": r.get::<_, f64>(4)?,
                            "end_time": r.get::<_, Option<f64>>(5)?,
                            "top_score": r.get::<_, Option<f64>>(6)?,
                        }))
                    })?;
                    Ok(mapped.filter_map(|r| r.ok()).collect::<Vec<_>>())
                })
                .map_err(|e| e.to_string())?;
            Ok(json!({ "events": rows, "count": rows.len() }))
        }
        "get_categorized_object_names" => {
            let cfg = state.cfg();
            let mut faces = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&cfg.face_dir) {
                for e in rd.flatten() {
                    if e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                        && let Some(n) = e.file_name().to_str()
                        && n != "train"
                    {
                        faces.push(n.to_string());
                    }
                }
            }
            faces.sort();
            Ok(json!({ "faces": faces }))
        }
        "find_similar_objects" => {
            let payload = if let Some(eid) = args.get("event_id").and_then(Value::as_str) {
                json!({ "event_id": eid })
            } else {
                json!(args.get("query").and_then(Value::as_str).unwrap_or(""))
            };
            let hits = state
                .embeddings
                .request("search_thumbnail", payload)
                .unwrap_or_else(|_| json!([]));
            Ok(json!({ "matches": hits }))
        }
        "set_camera_state" => {
            let cam = args
                .get("camera")
                .and_then(Value::as_str)
                .ok_or_else(|| "camera is required".to_string())?;
            let feature = args
                .get("feature")
                .and_then(Value::as_str)
                .ok_or_else(|| "feature is required".to_string())?;
            let val = args
                .get("state")
                .and_then(Value::as_str)
                .ok_or_else(|| "state is required".to_string())?;
            state
                .dispatcher
                .receive_inbound(&format!("{cam}/{feature}/set"), json!(val));
            Ok(json!({ "success": true, "camera": cam, "feature": feature, "state": val }))
        }
        other => Err(format!("Unknown tool '{other}'")),
    }
}

async fn execute_chat_tool(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ExecuteToolBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let st = state.clone();
    let res = tokio::task::spawn_blocking(move || {
        execute_tool_inner(&st, &body.tool_name, &body.arguments)
    })
    .await;
    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => json_error(StatusCode::BAD_REQUEST, e),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<Value>,
    #[serde(default = "default_max_iters")]
    max_tool_iterations: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tool_decisions: HashMap<String, String>,
}

fn default_max_iters() -> usize {
    5
}

async fn chat_completion(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<ChatCompletionRequest>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    let Some((_name, _pcfg, client)) = state.genai.client_for_role("chat") else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "GenAI chat provider is not configured",
        );
    };

    let tools = default_chat_tool_definitions();
    let write_tools: HashSet<String> = tools
        .iter()
        .filter(|t| t.get("access").and_then(Value::as_str) == Some("write"))
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .map(String::from)
        })
        .collect();

    let max_iters = body.max_tool_iterations.clamp(1, 10);
    let st = state.clone();
    let want_stream = body.stream;
    let decisions = body.tool_decisions;
    let mut messages = body.messages;

    let run = tokio::task::spawn_blocking(move || -> Result<(Value, Vec<Value>, usize), String> {
        let mut all_tool_calls = Vec::new();
        let mut last_msg = json!({
            "role": "assistant",
            "content": "",
            "reasoning": Value::Null,
            "tool_calls": [],
        });
        let mut finish_reason = "stop".to_string();
        let mut iters = 0usize;

        for _ in 0..max_iters {
            iters += 1;
            let res = client.chat_with_tools(&messages, &tools, Some("auto"))?;
            finish_reason = res.finish_reason.clone();

            let tc_json: Vec<Value> = res
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments.to_string(),
                        }
                    })
                })
                .collect();

            last_msg = json!({
                "role": "assistant",
                "content": res.content.clone().unwrap_or_default(),
                "reasoning": res.reasoning.clone(),
                "tool_calls": tc_json,
            });
            messages.push(last_msg.clone());

            if res.tool_calls.is_empty() {
                break;
            }

            // Check write-tool approval gate
            let pending_write: Vec<Value> = res
                .tool_calls
                .iter()
                .filter(|tc| write_tools.contains(&tc.name) && !decisions.contains_key(&tc.id))
                .map(|tc| json!({ "id": tc.id, "name": tc.name, "arguments": tc.arguments }))
                .collect();
            if !pending_write.is_empty() {
                return Ok((
                    json!({
                        "approval_required": pending_write,
                        "message": last_msg,
                        "finish_reason": "approval_required",
                        "tool_iterations": iters,
                        "tool_calls": all_tool_calls,
                        "messages": messages,
                    }),
                    all_tool_calls,
                    iters,
                ));
            }

            for tc in res.tool_calls {
                let approved = decisions
                    .get(&tc.id)
                    .map(|d| d == "approve")
                    .unwrap_or(true);
                let out_val = if approved {
                    execute_tool_inner(&st, &tc.name, &tc.arguments)
                        .unwrap_or_else(|e| json!({ "error": e }))
                } else {
                    json!({ "rejected": true })
                };
                all_tool_calls.push(json!({
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "result": out_val,
                }));
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": out_val.to_string(),
                }));
            }
        }

        Ok((
            json!({
                "message": last_msg,
                "finish_reason": finish_reason,
                "tool_iterations": iters,
                "tool_calls": all_tool_calls,
                "messages": messages,
            }),
            all_tool_calls,
            iters,
        ))
    })
    .await;

    match run {
        Ok(Ok((result, _, _))) => {
            if !want_stream {
                return Json(result).into_response();
            }
            let mut ndjson = String::new();
            if let Some(pending) = result.get("approval_required") {
                ndjson.push_str(&format!(
                    "{}\n",
                    json!({ "type": "approval_required", "tool_calls": pending })
                ));
            } else {
                if let Some(r) = result["message"]["reasoning"].as_str()
                    && !r.is_empty()
                {
                    ndjson.push_str(&format!("{}\n", json!({ "type": "reasoning", "delta": r })));
                }
                if let Some(c) = result["message"]["content"].as_str()
                    && !c.is_empty()
                {
                    ndjson.push_str(&format!("{}\n", json!({ "type": "content", "delta": c })));
                }
            }
            ndjson.push_str(&format!(
                "{}\n",
                json!({ "type": "messages", "messages": result["messages"] })
            ));
            ndjson.push_str(&format!("{}\n", json!({ "type": "done" })));
            let mut resp = Response::new(Body::from(ndjson));
            resp.headers_mut().insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/x-ndjson"),
            );
            resp.headers_mut()
                .insert("x-accel-buffering", HeaderValue::from_static("no"));
            resp
        }
        Ok(Err(e)) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct VlmMonitorBody {
    camera: String,
    condition: String,
    #[serde(default = "default_vlm_dur")]
    max_duration_minutes: u32,
    #[serde(default)]
    labels: Vec<String>,
    #[serde(default)]
    zones: Vec<String>,
}

fn default_vlm_dur() -> u32 {
    60
}

async fn start_vlm_monitor(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(body): Json<VlmMonitorBody>,
) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if !cfg.cameras.contains_key(&body.camera) {
        return json_error(StatusCode::NOT_FOUND, "Camera not found");
    }
    if let Err(resp) = require_camera_access(&headers, &cfg, &body.camera) {
        return resp;
    }
    if state.genai.client_for_role("chat").is_none() {
        return json_error(StatusCode::BAD_REQUEST, "No vision chat model configured");
    }
    if state
        .genai
        .get_vlm_job()
        .is_some_and(|j| j.status == "running")
    {
        return json_error(StatusCode::CONFLICT, "A VLM watch job is already running");
    }

    let username = get_current_user(&headers)
        .map(|(u, _)| u)
        .unwrap_or_else(|_| "admin".to_string());
    let job_id = format!("vlm_{}", random_hex(8));
    let job = VlmWatchJob {
        id: job_id.clone(),
        job_type: "vlm_watch".to_string(),
        status: "running".to_string(),
        start_time: now_ts(),
        end_time: None,
        error_message: None,
        results: None,
        camera: body.camera,
        condition: body.condition,
        max_duration_minutes: body.max_duration_minutes.clamp(1, 1440),
        labels: body.labels,
        zones: body.zones,
        last_reasoning: None,
        notification_message: None,
        iteration_count: 0,
        username,
    };
    state.genai.set_vlm_job(Some(job));

    (
        StatusCode::CREATED,
        Json(json!({ "success": true, "job_id": job_id })),
    )
        .into_response()
}

async fn get_vlm_monitor(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    match state.genai.get_vlm_job() {
        Some(job) if job.status == "running" => {
            let mut v = serde_json::to_value(job).unwrap_or_else(|_| json!({}));
            if let Some(obj) = v.as_object_mut() {
                obj.insert("active".to_string(), json!(true));
            }
            Json(v).into_response()
        }
        _ => Json(json!({ "active": false })).into_response(),
    }
}

async fn stop_vlm_monitor(State(state): State<ApiState>, headers: HeaderMap) -> Response {
    let cfg = state.cfg();
    if let Err(resp) = require_role(&headers, &cfg, &["admin"]) {
        return resp;
    }
    if state.genai.get_vlm_job().is_none() {
        return json_error(StatusCode::NOT_FOUND, "No active VLM watch job");
    }
    state.genai.set_vlm_job(None);
    Json(json!({ "success": true })).into_response()
}
