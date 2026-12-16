//! Canonical route table and OpenAPI auth spec verifier/generator for
//! `docs/static/frigate-api.yaml` (replaces `generate_api_auth_spec.py`
//! once Python is removed in Step 1.5).

use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthLevel {
    Public,
    Any,
    Camera,
    AllCameras,
    Admin,
}

impl AuthLevel {
    pub const fn as_role_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Any => "any",
            Self::Camera => "camera",
            Self::AllCameras => "all_cameras",
            Self::Admin => "admin",
        }
    }

    pub const fn security_scheme(self) -> Option<&'static str> {
        match self {
            Self::Public => None,
            Self::Any | Self::Camera | Self::AllCameras => Some("frigateUserAuth"),
            Self::Admin => Some("frigateAdminAuth"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RouteSpec {
    pub method: &'static str,
    pub path: &'static str,
    pub auth: AuthLevel,
}

use AuthLevel::{Admin, AllCameras, Any, Camera, Public};

/// Complete 193-operation route table matching `docs/static/frigate-api.yaml`.
pub const ROUTE_SPECS: &[RouteSpec] = &[
    // auth (10)
    RouteSpec {
        method: "GET",
        path: "/auth/first_time_login",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/auth",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/profile",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/logout",
        auth: Public,
    },
    RouteSpec {
        method: "POST",
        path: "/login",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/users",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/users",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/users/{username}",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/users/{username}/password",
        auth: Any,
    },
    RouteSpec {
        method: "PUT",
        path: "/users/{username}/role",
        auth: Admin,
    },
    // camera (18)
    RouteSpec {
        method: "GET",
        path: "/go2rtc/streams",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/restream/streams",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/go2rtc/streams/{stream_name}",
        auth: Camera,
    },
    RouteSpec {
        method: "PUT",
        path: "/go2rtc/streams/{stream_name}",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/go2rtc/streams/{stream_name}",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/restream/streams/{stream_name}",
        auth: Camera,
    },
    RouteSpec {
        method: "PUT",
        path: "/restream/streams/{stream_name}",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/restream/streams/{stream_name}",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/go2rtc/streams/{stream_name}/bitrate",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/restream/streams/{stream_name}/bitrate",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/ffprobe",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/keyframe_analysis",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/ffprobe/snapshot",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/reolink/detect",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/onvif/probe",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/cameras/{camera_name}",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/camera/{camera_name}/set/{feature}/{sub_command}",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/camera/{camera_name}/set/{feature}",
        auth: Admin,
    },
    // chat (6)
    RouteSpec {
        method: "GET",
        path: "/chat/tools",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/chat/execute",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/chat/completion",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/vlm/monitor",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/vlm/monitor",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/vlm/monitor",
        auth: Admin,
    },
    // classification (25)
    RouteSpec {
        method: "GET",
        path: "/faces",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/reprocess",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/train/{name}/classify",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/{name}/create",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/{name}/register",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/recognize",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/{name}/reclassify",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/faces/{name}/delete",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/faces/{old_name}/rename",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/lpr/reprocess",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/reindex",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/audio/transcribe",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/classification/{name}/dataset",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/classification/attributes",
        auth: AllCameras,
    },
    RouteSpec {
        method: "GET",
        path: "/classification/{name}/train",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/train",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/dataset/{category}/delete",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/dataset/{category}/reclassify",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/classification/{name}/dataset/{old_category}/rename",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/dataset/categorize",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/dataset/{category}/create",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/{name}/train/delete",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/generate_examples/state",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/classification/generate_examples/object",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/classification/{name}",
        auth: Admin,
    },
    // review (11)
    RouteSpec {
        method: "GET",
        path: "/review",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/review_ids",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/review/summary",
        auth: Any,
    },
    RouteSpec {
        method: "POST",
        path: "/reviews/viewed",
        auth: Camera,
    },
    RouteSpec {
        method: "POST",
        path: "/reviews/delete",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/review/activity/motion",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/review/event/{event_id}",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/review/{review_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "PUT",
        path: "/review/{review_id}/regenerate_description",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/review/{review_id}/viewed",
        auth: Camera,
    },
    RouteSpec {
        method: "POST",
        path: "/review/summarize/start/{start_ts}/end/{end_ts}",
        auth: AllCameras,
    },
    // app (31)
    RouteSpec {
        method: "GET",
        path: "/",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/config/schema.json",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/version",
        auth: Public,
    },
    RouteSpec {
        method: "GET",
        path: "/stats",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/stats/history",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/metrics",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/genai/models",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/genai/roles",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/genai/probe",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/config",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/profiles",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/profile/active",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/ffmpeg/presets",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/config/raw_paths",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/config/raw",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/config/save",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/config/set",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/vainfo",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/nvinfo",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/logs/{service}",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/restart",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/media/sync",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/media/sync/current",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/media/sync/status/{job_id}",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/labels",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/sub_labels",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/categorized_object_names",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/audio_labels",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/recognized_license_plates",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/timeline",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/timeline/hourly",
        auth: Any,
    },
    // preview (3)
    RouteSpec {
        method: "GET",
        path: "/preview/{camera_name}/start/{start_ts}/end/{end_ts}",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/preview/{year_month}/{day}/{hour}/{camera_name}/{tz_name}",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/preview/{camera_name}/start/{start_ts}/end/{end_ts}/frames",
        auth: Camera,
    },
    // notifications (2)
    RouteSpec {
        method: "GET",
        path: "/notifications/pubkey",
        auth: Any,
    },
    RouteSpec {
        method: "POST",
        path: "/notifications/register",
        auth: Any,
    },
    // exports & cases (16)
    RouteSpec {
        method: "GET",
        path: "/exports",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/cases",
        auth: Any,
    },
    RouteSpec {
        method: "POST",
        path: "/cases",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/cases/{case_id}",
        auth: Any,
    },
    RouteSpec {
        method: "PATCH",
        path: "/cases/{case_id}",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/cases/{case_id}",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/cases/{case_id}/download",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/jobs/export",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/jobs/export/{export_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "POST",
        path: "/exports/batch",
        auth: Any,
    },
    RouteSpec {
        method: "POST",
        path: "/export/{camera_name}/start/{start_time}/end/{end_time}",
        auth: Camera,
    },
    RouteSpec {
        method: "PATCH",
        path: "/export/{event_id}/rename",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/export/custom/{camera_name}/start/{start_time}/end/{end_time}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/exports/{export_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "POST",
        path: "/exports/delete",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/exports/reassign",
        auth: Admin,
    },
    // hardware (2)
    RouteSpec {
        method: "GET",
        path: "/hardware/probe",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/hardware/hwaccel",
        auth: Admin,
    },
    // notices (7)
    RouteSpec {
        method: "GET",
        path: "/notices",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/notices/stats",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/notices/muted_checks",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/notices/hidden",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/notices/acknowledge",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/notices/mute",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/notices/unhide",
        auth: Admin,
    },
    // events & triggers (20)
    RouteSpec {
        method: "GET",
        path: "/events",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/events/explore",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/event_ids",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/events/search",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/events/summary",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "DELETE",
        path: "/events/{event_id}",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/events/{event_id}/sub_label",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/events/{event_id}/recognized_license_plate",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/events/{event_id}/attributes",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/events/{event_id}/description",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/events/{event_id}/description/regenerate",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/description/generate",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/events/",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/events/{camera_name}/{label}/create",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/events/{event_id}/end",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/trigger/embedding",
        auth: Admin,
    },
    RouteSpec {
        method: "PUT",
        path: "/trigger/embedding/{camera_name}/{name}",
        auth: Admin,
    },
    RouteSpec {
        method: "DELETE",
        path: "/trigger/embedding/{camera_name}/{name}",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/triggers/status/{camera_name}",
        auth: Admin,
    },
    // media & vod (28)
    RouteSpec {
        method: "GET",
        path: "/{camera_name}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/ptz/info",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/latest.{extension}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/recordings/{frame_time}/snapshot.{format}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/start/{start_ts}/end/{end_ts}/clip.mp4",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/{camera_name}/start/{start_ts}/end/{end_ts}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/{year_month}/{day}/{hour}/{camera_name}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/{year_month}/{day}/{hour}/{camera_name}/{tz_name}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/event/{event_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/clip/{camera_name}/start/{start_ts}/end/{end_ts}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/vod/{camera_name}/{stream}/start/{start_ts}/end/{end_ts}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}/snapshot.jpg",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}/thumbnail.{extension}",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/grid.jpg",
        auth: Camera,
    },
    RouteSpec {
        method: "DELETE",
        path: "/{camera_name}/region_grid",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}/snapshot-clean.webp",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}/clip.mp4",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/review/{review_id}/clip.mp4",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/events/{event_id}/preview.gif",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.gif",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/start/{start_ts}/end/{end_ts}/preview.mp4",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/review/{event_id}/preview",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/preview/{file_name}/thumbnail.webp",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/preview/{file_name}/thumbnail.jpg",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/{label}/thumbnail.jpg",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/{label}/best.jpg",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/{label}/clip.mp4",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/{label}/snapshot.jpg",
        auth: Camera,
    },
    // motion search (3)
    RouteSpec {
        method: "POST",
        path: "/{camera_name}/search/motion",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/search/motion/{job_id}",
        auth: Camera,
    },
    RouteSpec {
        method: "POST",
        path: "/{camera_name}/search/motion/{job_id}/cancel",
        auth: Camera,
    },
    // recordings (7)
    RouteSpec {
        method: "GET",
        path: "/recordings/storage",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/recordings/summary",
        auth: Any,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/recordings/summary",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/recordings/coverage",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/{camera_name}/recordings",
        auth: Camera,
    },
    RouteSpec {
        method: "GET",
        path: "/recordings/unavailable",
        auth: Any,
    },
    RouteSpec {
        method: "DELETE",
        path: "/recordings/start/{start}/end/{end}",
        auth: Admin,
    },
    // debug replay (4)
    RouteSpec {
        method: "POST",
        path: "/debug_replay/start",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/debug_replay/start_from_export",
        auth: Admin,
    },
    RouteSpec {
        method: "GET",
        path: "/debug_replay/status",
        auth: Admin,
    },
    RouteSpec {
        method: "POST",
        path: "/debug_replay/stop",
        auth: Admin,
    },
];

/// Parse `(METHOD, path) -> x-required-role` directly from `docs/static/frigate-api.yaml`
/// and verify 100% parity with `ROUTE_SPECS`.
pub fn verify_against_yaml(yaml_text: &str) -> Result<(), Vec<String>> {
    let mut yaml_ops: HashMap<(String, String), String> = HashMap::new();
    let mut current_path: Option<String> = None;
    let mut current_method: Option<String> = None;

    for line in yaml_text.lines() {
        if let Some(rest) = line.strip_prefix("  /")
            && let Some(p) = rest.strip_suffix(':')
        {
            current_path = Some(format!("/{p}"));
            current_method = None;
            continue;
        }
        if let Some(rest) = line.strip_prefix("    ")
            && !rest.starts_with(' ')
            && let Some(m) = rest.strip_suffix(':')
            && matches!(m, "get" | "post" | "put" | "patch" | "delete")
            && current_path.is_some()
        {
            current_method = Some(m.to_ascii_uppercase());
            continue;
        }
        if let Some(rest) = line.strip_prefix("      x-required-role:")
            && let (Some(p), Some(m)) = (&current_path, &current_method)
        {
            yaml_ops.insert((m.clone(), p.clone()), rest.trim().to_string());
            current_method = None;
        }
    }

    let mut rust_ops: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut diffs = Vec::new();
    for spec in ROUTE_SPECS {
        let key = (spec.method.to_string(), spec.path.to_string());
        if rust_ops
            .insert(key.clone(), spec.auth.as_role_str().to_string())
            .is_some()
        {
            diffs.push(format!("Duplicate Rust RouteSpec: {} {}", key.0, key.1));
        }
    }

    for (k, role) in &rust_ops {
        match yaml_ops.get(k) {
            None => diffs.push(format!("Missing from YAML: {} {}", k.0, k.1)),
            Some(yr) if yr != role => diffs.push(format!(
                "Auth mismatch for {} {}: rust={role}, yaml={yr}",
                k.0, k.1
            )),
            _ => {}
        }
    }
    for k in yaml_ops.keys() {
        if !rust_ops.contains_key(k) {
            diffs.push(format!("Missing from Rust ROUTE_SPECS: {} {}", k.0, k.1));
        }
    }

    if diffs.is_empty() { Ok(()) } else { Err(diffs) }
}

/// Emit a minimal OpenAPI 3.1 YAML skeleton annotated with `x-required-role`
/// and `security` from `ROUTE_SPECS`.
pub fn generate_minimal_openapi_yaml() -> String {
    let mut by_path: BTreeMap<&str, Vec<&RouteSpec>> = BTreeMap::new();
    for spec in ROUTE_SPECS {
        by_path.entry(spec.path).or_default().push(spec);
    }

    let mut out = String::from(
        "openapi: 3.1.0\ninfo:\n  title: ''\n  version: 0.19.0\nservers:\n  - url: https://demo.frigate.video/api\n  - url: http://localhost:5001/api\npaths:\n",
    );
    for (path, ops) in by_path {
        out.push_str(&format!("  {path}:\n"));
        for op in ops {
            out.push_str(&format!("    {}:\n", op.method.to_ascii_lowercase()));
            out.push_str(&format!(
                "      x-required-role: {}\n",
                op.auth.as_role_str()
            ));
            match op.auth.security_scheme() {
                None => out.push_str("      security: []\n"),
                Some(scheme) => {
                    out.push_str(&format!("      security:\n        - {scheme}: []\n"));
                }
            }
        }
    }
    out.push_str(
        "components:\n  securitySchemes:\n    frigateAdminAuth:\n      type: apiKey\n      in: cookie\n      name: frigate_token\n    frigateUserAuth:\n      type: apiKey\n      in: cookie\n      name: frigate_token\n",
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_specs_match_committed_openapi_yaml() {
        let yaml_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/static/frigate-api.yaml");
        let yaml_text = std::fs::read_to_string(&yaml_path)
            .expect("docs/static/frigate-api.yaml must be readable");
        if let Err(diffs) = verify_against_yaml(&yaml_text) {
            panic!(
                "Rust ROUTE_SPECS drifted from docs/static/frigate-api.yaml:\n{}",
                diffs.join("\n")
            );
        }
        assert_eq!(ROUTE_SPECS.len(), 193);
    }
}
