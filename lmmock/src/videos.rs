//! Mock of the OpenAI async Videos API (`/v1/videos`).
//!
//! Jobs are kept in memory. A job's status is derived from the time elapsed
//! since creation relative to the configured latency:
//!   - first 10% of latency: `queued`, progress 0
//!   - until latency elapses: `in_progress`, progress 1..99
//!   - afterwards: `completed` (or `failed` if requested via `mock-result-type: Video failed`)

use axum::{
    Json, Router,
    extract::{FromRequest, Multipart, Path, Query, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_MODEL: &str = "sora-2";
const DEFAULT_SECONDS: &str = "4";
const DEFAULT_SIZE: &str = "720x1280";
const VALID_SECONDS: &[&str] = &["4", "8", "12"];
const VALID_SIZES: &[&str] = &["720x1280", "1280x720", "1024x1792", "1792x1024"];
const ASSET_TTL_SECS: u64 = 3600;

/// Minimal `ftyp` box so clients sniffing the bytes see an MP4. Not playable;
/// pass `--video-file` to serve a real clip.
const STUB_MP4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom";
/// 1x1 lossless WebP.
const STUB_WEBP: &[u8] = &[
    0x52, 0x49, 0x46, 0x46, 0x1a, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c,
    0x0d, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x10, 0x07, 0x10, 0x11, 0x11, 0x88, 0x88, 0xfe,
    0x07, 0x00,
];
/// 1x1 baseline JPEG.
const STUB_JPEG: &[u8] = &[
    0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x03, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x02, 0x02,
    0x02, 0x03, 0x03, 0x03, 0x03, 0x04, 0x06, 0x04, 0x04, 0x04, 0x04, 0x04, 0x08, 0x06, 0x06, 0x05,
    0x06, 0x09, 0x08, 0x0a, 0x0a, 0x09, 0x08, 0x09, 0x09, 0x0a, 0x0c, 0x0f, 0x0c, 0x0a, 0x0b, 0x0e,
    0x0b, 0x09, 0x09, 0x0d, 0x11, 0x0d, 0x0e, 0x0f, 0x10, 0x10, 0x11, 0x10, 0x0a, 0x0c, 0x12, 0x13,
    0x12, 0x10, 0x13, 0x0f, 0x10, 0x10, 0x10, 0xff, 0xc9, 0x00, 0x0b, 0x08, 0x00, 0x01, 0x00, 0x01,
    0x01, 0x01, 0x11, 0x00, 0xff, 0xcc, 0x00, 0x06, 0x00, 0x10, 0x10, 0x05, 0xff, 0xda, 0x00, 0x08,
    0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0xd2, 0xcf, 0x20, 0xff, 0xd9,
];

#[derive(Clone)]
pub struct VideoState {
    pub pretty: bool,
    pub latency: Duration,
    pub video_bytes: Option<Arc<Vec<u8>>>,
    pub request_log: Option<Arc<Mutex<File>>>,
    store: Arc<Mutex<Store>>,
}

impl VideoState {
    pub fn new(
        pretty: bool,
        latency: Duration,
        video_bytes: Option<Vec<u8>>,
        request_log: Option<Arc<Mutex<File>>>,
    ) -> Self {
        Self {
            pretty,
            latency,
            video_bytes: video_bytes.map(Arc::new),
            request_log,
            store: Arc::new(Mutex::new(Store::default())),
        }
    }
}

#[derive(Default)]
struct Store {
    /// Insertion order, oldest first.
    order: Vec<String>,
    jobs: HashMap<String, VideoJob>,
}

#[derive(Clone)]
struct VideoJob {
    id: String,
    model: String,
    prompt: String,
    seconds: String,
    size: String,
    created_at: u64,
    started: Instant,
    latency: Duration,
    fail: bool,
    remixed_from: Option<String>,
}

#[derive(PartialEq)]
enum Status {
    Queued,
    InProgress,
    Completed,
    Failed,
}

impl VideoJob {
    fn status(&self) -> (Status, u32) {
        let frac = if self.latency.is_zero() {
            1.0
        } else {
            self.started.elapsed().as_secs_f64() / self.latency.as_secs_f64()
        };
        if frac >= 1.0 {
            let s = if self.fail { Status::Failed } else { Status::Completed };
            (s, 100)
        } else if frac < 0.1 {
            (Status::Queued, 0)
        } else {
            (Status::InProgress, ((frac * 100.0) as u32).clamp(1, 99))
        }
    }

    fn to_json(&self) -> Value {
        let (status, progress) = self.status();
        let done = matches!(status, Status::Completed | Status::Failed);
        let completed_at = done.then(|| self.created_at + self.latency.as_secs_f64().ceil() as u64);
        let expires_at = (status == Status::Completed).then(|| completed_at.unwrap() + ASSET_TTL_SECS);
        let error = (status == Status::Failed).then(|| {
            json!({
                "code": "video_generation_failed",
                "message": "Mock video generation failed."
            })
        });
        let status = match status {
            Status::Queued => "queued",
            Status::InProgress => "in_progress",
            Status::Completed => "completed",
            Status::Failed => "failed",
        };
        json!({
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": status,
            "progress": progress,
            "created_at": self.created_at,
            "completed_at": completed_at,
            "expires_at": expires_at,
            "prompt": self.prompt,
            "seconds": self.seconds,
            "size": self.size,
            "remixed_from_video_id": self.remixed_from,
            "error": error,
        })
    }
}

pub fn router(state: VideoState) -> Router {
    Router::new()
        .route("/v1/videos", post(create_video).get(list_videos))
        .route("/v1/videos/{video_id}", get(retrieve_video).delete(delete_video))
        .route("/v1/videos/{video_id}/content", get(video_content))
        .route("/v1/videos/{video_id}/remix", post(remix_video))
        .with_state(state)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn new_video_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("video_{:016x}{:08x}", nanos, n)
}

fn json_response(status: StatusCode, data: Value, pretty: bool) -> Response {
    if pretty {
        (
            status,
            [(header::CONTENT_TYPE, "application/json")],
            serde_json::to_string_pretty(&data).unwrap(),
        )
            .into_response()
    } else {
        (status, Json(data)).into_response()
    }
}

fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
    pretty: bool,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    });
    json_response(status, body, pretty)
}

fn not_found(id: &str, pretty: bool) -> Response {
    error_response(
        StatusCode::NOT_FOUND,
        format!("Video with id '{id}' not found."),
        None,
        Some("video_not_found"),
        pretty,
    )
}

fn log_request(state: &VideoState, endpoint: &str, body: &Value) {
    if let Some(log) = &state.request_log {
        if let Ok(mut file) = log.lock() {
            let entry = json!({
                "endpoint": endpoint,
                "timestamp": now_secs(),
                "body": body,
            });
            let _ = serde_json::to_writer(&mut *file, &entry);
            let _ = writeln!(file);
        }
    }
}

fn wants_failure(headers: &HeaderMap) -> bool {
    headers
        .get("mock-result-type")
        .is_some_and(|v| v == "Video failed")
}

/// Reads the create body as either `multipart/form-data` (what the OpenAI SDKs
/// send) or JSON. File fields such as `input_reference` are recorded by name only.
async fn read_create_body(state: &VideoState, req: Request) -> Result<Value, Response> {
    let is_multipart = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"));

    let bad = |msg: String| error_response(StatusCode::BAD_REQUEST, msg, None, None, state.pretty);

    if is_multipart {
        let mut mp = Multipart::from_request(req, state)
            .await
            .map_err(|e| bad(e.body_text()))?;
        let mut obj = serde_json::Map::new();
        while let Some(field) = mp.next_field().await.map_err(|e| bad(e.body_text()))? {
            let name = field.name().unwrap_or_default().to_string();
            if let Some(filename) = field.file_name().map(str::to_string) {
                let content_type = field.content_type().map(str::to_string);
                let len = field.bytes().await.map_err(|e| bad(e.body_text()))?.len();
                obj.insert(
                    name,
                    json!({"filename": filename, "content_type": content_type, "bytes": len}),
                );
            } else {
                let text = field.text().await.map_err(|e| bad(e.body_text()))?;
                obj.insert(name, Value::String(text));
            }
        }
        Ok(Value::Object(obj))
    } else {
        let Json(v) = Json::<Value>::from_request(req, state)
            .await
            .map_err(|e| bad(e.body_text()))?;
        Ok(v)
    }
}

/// `seconds` may arrive as a string (multipart / spec) or a number (loose JSON clients).
fn str_field(body: &Value, key: &str) -> Option<String> {
    match body.get(key)? {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

pub async fn create_video(State(state): State<VideoState>, headers: HeaderMap, req: Request) -> Response {
    let body = match read_create_body(&state, req).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    log_request(&state, "POST /v1/videos", &body);

    let Some(prompt) = str_field(&body, "prompt").filter(|p| !p.is_empty()) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Missing required parameter: 'prompt'.",
            Some("prompt"),
            Some("missing_required_parameter"),
            state.pretty,
        );
    };
    let seconds = str_field(&body, "seconds").unwrap_or_else(|| DEFAULT_SECONDS.into());
    if !VALID_SECONDS.contains(&seconds.as_str()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid value: '{seconds}'. Supported values are: {VALID_SECONDS:?}."),
            Some("seconds"),
            Some("invalid_value"),
            state.pretty,
        );
    }
    let size = str_field(&body, "size").unwrap_or_else(|| DEFAULT_SIZE.into());
    if !VALID_SIZES.contains(&size.as_str()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("Invalid value: '{size}'. Supported values are: {VALID_SIZES:?}."),
            Some("size"),
            Some("invalid_value"),
            state.pretty,
        );
    }

    let job = VideoJob {
        id: new_video_id(),
        model: str_field(&body, "model").unwrap_or_else(|| DEFAULT_MODEL.into()),
        prompt,
        seconds,
        size,
        created_at: now_secs(),
        started: Instant::now(),
        latency: state.latency,
        fail: wants_failure(&headers),
        remixed_from: None,
    };
    let out = job.to_json();
    insert(&state, job);
    json_response(StatusCode::OK, out, state.pretty)
}

fn insert(state: &VideoState, job: VideoJob) {
    let mut store = state.store.lock().unwrap();
    store.order.push(job.id.clone());
    store.jobs.insert(job.id.clone(), job);
}

pub async fn retrieve_video(State(state): State<VideoState>, Path(id): Path<String>) -> Response {
    let store = state.store.lock().unwrap();
    match store.jobs.get(&id) {
        Some(job) => json_response(StatusCode::OK, job.to_json(), state.pretty),
        None => not_found(&id, state.pretty),
    }
}

pub async fn delete_video(State(state): State<VideoState>, Path(id): Path<String>) -> Response {
    let mut store = state.store.lock().unwrap();
    if store.jobs.remove(&id).is_none() {
        return not_found(&id, state.pretty);
    }
    store.order.retain(|x| x != &id);
    json_response(
        StatusCode::OK,
        json!({"id": id, "object": "video.deleted", "deleted": true}),
        state.pretty,
    )
}

#[derive(Deserialize)]
pub struct ListQuery {
    after: Option<String>,
    limit: Option<usize>,
    order: Option<String>,
}

pub async fn list_videos(State(state): State<VideoState>, Query(q): Query<ListQuery>) -> Response {
    let store = state.store.lock().unwrap();
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let mut ids: Vec<&String> = store.order.iter().collect();
    if q.order.as_deref() != Some("asc") {
        ids.reverse();
    }
    if let Some(after) = &q.after {
        if let Some(pos) = ids.iter().position(|id| *id == after) {
            ids.drain(..=pos);
        }
    }
    let has_more = ids.len() > limit;
    let data: Vec<Value> = ids
        .iter()
        .take(limit)
        .map(|id| store.jobs[*id].to_json())
        .collect();
    let first_id = data.first().map(|v| v["id"].clone());
    let last_id = data.last().map(|v| v["id"].clone());
    json_response(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": data,
            "first_id": first_id,
            "last_id": last_id,
            "has_more": has_more,
        }),
        state.pretty,
    )
}

#[derive(Deserialize)]
pub struct ContentQuery {
    variant: Option<String>,
}

pub async fn video_content(
    State(state): State<VideoState>,
    Path(id): Path<String>,
    Query(q): Query<ContentQuery>,
) -> Response {
    let status = {
        let store = state.store.lock().unwrap();
        match store.jobs.get(&id) {
            Some(job) => job.status().0,
            None => return not_found(&id, state.pretty),
        }
    };
    if status != Status::Completed {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("Video '{id}' is not ready. Content is only available for completed videos."),
            None,
            Some("video_not_ready"),
            state.pretty,
        );
    }
    let variant = q.variant.as_deref().unwrap_or("video");
    let (content_type, bytes): (&str, Vec<u8>) = match variant {
        "video" => (
            "video/mp4",
            state
                .video_bytes
                .as_ref()
                .map(|b| b.as_ref().clone())
                .unwrap_or_else(|| STUB_MP4.to_vec()),
        ),
        "thumbnail" => ("image/webp", STUB_WEBP.to_vec()),
        "spritesheet" => ("image/jpeg", STUB_JPEG.to_vec()),
        other => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!(
                    "Invalid value: '{other}'. Supported values are: 'video', 'thumbnail', and 'spritesheet'."
                ),
                Some("variant"),
                Some("invalid_value"),
                state.pretty,
            );
        }
    };
    (StatusCode::OK, [(header::CONTENT_TYPE, content_type)], bytes).into_response()
}

#[derive(Deserialize, serde::Serialize)]
pub struct RemixRequest {
    prompt: Option<String>,
}

pub async fn remix_video(
    State(state): State<VideoState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<RemixRequest>,
) -> Response {
    log_request(
        &state,
        "POST /v1/videos/{video_id}/remix",
        &json!({"video_id": id, "prompt": body.prompt}),
    );
    let Some(prompt) = body.prompt.filter(|p| !p.is_empty()) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Missing required parameter: 'prompt'.",
            Some("prompt"),
            Some("missing_required_parameter"),
            state.pretty,
        );
    };
    let source = {
        let store = state.store.lock().unwrap();
        match store.jobs.get(&id) {
            Some(job) => job.clone(),
            None => return not_found(&id, state.pretty),
        }
    };
    if source.status().0 != Status::Completed {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!("Video '{id}' must be completed before it can be remixed."),
            None,
            Some("video_not_ready"),
            state.pretty,
        );
    }
    let job = VideoJob {
        id: new_video_id(),
        prompt,
        created_at: now_secs(),
        started: Instant::now(),
        latency: state.latency,
        fail: wants_failure(&headers),
        remixed_from: Some(source.id.clone()),
        ..source
    };
    let out = job.to_json();
    insert(&state, job);
    json_response(StatusCode::OK, out, state.pretty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum_test::TestServer;
    use axum_test::multipart::MultipartForm;

    fn server(latency: Duration) -> TestServer {
        TestServer::new(router(VideoState::new(false, latency, None, None)))
    }

    #[tokio::test]
    async fn test_create_json_and_complete() {
        let s = server(Duration::ZERO);
        let resp = s
            .post("/v1/videos")
            .json(&json!({"prompt": "a cat", "model": "sora-2-pro", "seconds": "8", "size": "1280x720"}))
            .await;
        resp.assert_status_ok();
        let v: Value = resp.json();
        assert_eq!(v["object"], "video");
        assert_eq!(v["status"], "completed");
        assert_eq!(v["model"], "sora-2-pro");
        assert_eq!(v["seconds"], "8");
        assert!(v["id"].as_str().unwrap().starts_with("video_"));

        let id = v["id"].as_str().unwrap();
        let content = s.get(&format!("/v1/videos/{id}/content")).await;
        content.assert_status_ok();
        assert_eq!(content.header("content-type"), "video/mp4");

        let thumb = s
            .get(&format!("/v1/videos/{id}/content"))
            .add_query_param("variant", "thumbnail")
            .await;
        assert_eq!(thumb.header("content-type"), "image/webp");
    }

    #[tokio::test]
    async fn test_create_multipart_defaults() {
        let s = server(Duration::ZERO);
        let form = MultipartForm::new().add_text("prompt", "a dog");
        let resp = s.post("/v1/videos").multipart(form).await;
        resp.assert_status_ok();
        let v: Value = resp.json();
        assert_eq!(v["model"], DEFAULT_MODEL);
        assert_eq!(v["seconds"], DEFAULT_SECONDS);
        assert_eq!(v["size"], DEFAULT_SIZE);
    }

    #[tokio::test]
    async fn test_async_progression() {
        let s = server(Duration::from_secs(60));
        let v: Value = s.post("/v1/videos").json(&json!({"prompt": "x"})).await.json();
        assert_eq!(v["status"], "queued");
        assert_eq!(v["progress"], 0);
        assert!(v["completed_at"].is_null());

        let id = v["id"].as_str().unwrap();
        let content = s.get(&format!("/v1/videos/{id}/content")).await;
        content.assert_status_bad_request();

        let remix = s
            .post(&format!("/v1/videos/{id}/remix"))
            .json(&json!({"prompt": "y"}))
            .await;
        remix.assert_status_bad_request();
    }

    #[tokio::test]
    async fn test_failure_and_validation() {
        let s = server(Duration::ZERO);
        let v: Value = s
            .post("/v1/videos")
            .add_header("mock-result-type", "Video failed")
            .json(&json!({"prompt": "x"}))
            .await
            .json();
        assert_eq!(v["status"], "failed");
        assert_eq!(v["error"]["code"], "video_generation_failed");

        s.post("/v1/videos").json(&json!({})).await.assert_status_bad_request();
        s.post("/v1/videos")
            .json(&json!({"prompt": "x", "seconds": "5"}))
            .await
            .assert_status_bad_request();
        s.get("/v1/videos/video_nope").await.assert_status_not_found();
    }

    #[tokio::test]
    async fn test_list_remix_delete() {
        let s = server(Duration::ZERO);
        let a: Value = s.post("/v1/videos").json(&json!({"prompt": "a"})).await.json();
        let a_id = a["id"].as_str().unwrap().to_string();

        let r: Value = s
            .post(&format!("/v1/videos/{a_id}/remix"))
            .json(&json!({"prompt": "b"}))
            .await
            .json();
        assert_eq!(r["remixed_from_video_id"], a_id);
        assert_eq!(r["prompt"], "b");

        let list: Value = s.get("/v1/videos").await.json();
        assert_eq!(list["object"], "list");
        assert_eq!(list["data"].as_array().unwrap().len(), 2);
        assert_eq!(list["first_id"], r["id"]); // desc by default

        let page: Value = s
            .get("/v1/videos")
            .add_query_param("limit", "1")
            .add_query_param("order", "asc")
            .await
            .json();
        assert_eq!(page["data"][0]["id"], a_id);
        assert_eq!(page["has_more"], true);

        let d: Value = s.delete(&format!("/v1/videos/{a_id}")).await.json();
        assert_eq!(d["object"], "video.deleted");
        assert_eq!(d["deleted"], true);
        s.get(&format!("/v1/videos/{a_id}")).await.assert_status_not_found();
    }
}
