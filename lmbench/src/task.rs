//! Async task APIs: submit a task, then poll it by id until it reaches a terminal status.

use crate::args::Args;
use crate::client_wrapper::ClientWrapper;
use crate::jq;
use crate::record::Record;
use serde_json::{Value, from_str};
use std::fmt;
use std::time::{Duration, Instant};

const SUCCESS_STATUSES: [&str; 4] = ["completed", "succeeded", "success", "done"];
const FAILURE_STATUSES: [&str; 6] = [
    "failed",
    "error",
    "cancelled",
    "canceled",
    "expired",
    "timeout",
];

pub struct TaskResult {
    /// task id assigned by the server
    pub id: String,
    pub status: String,
    /// submit sent until the terminal status is observed
    pub duration: Duration,
    /// latency of the submit request
    pub submit: Duration,
    pub polls: usize,
    /// server reported `started_at - created_at`
    pub queue: Option<Duration>,
    /// server reported `completed_at - started_at`
    pub run: Option<Duration>,
    /// server reported `completed_at - created_at`
    pub server_latency: Option<Duration>,
    /// last response body
    pub body: String,
}

/// A submitted task that did not complete; `code` groups failures in the stats
#[derive(Debug)]
pub struct TaskFailure {
    pub code: String,
    pub message: String,
}

impl fmt::Display for TaskFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "task failed: {}, {}", self.code, self.message)
    }
}

impl std::error::Error for TaskFailure {}

fn failure(code: impl Into<String>, id: &str, message: impl fmt::Display) -> anyhow::Error {
    TaskFailure {
        code: code.into(),
        message: format!("id: {}, {}", id, message),
    }
    .into()
}

fn jq_string(expr: &str, json: &Value) -> Option<String> {
    match jq::jq(expr, json).into_iter().next()? {
        Value::String(s) => Some(s),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Epoch timestamp in seconds, also accepting milliseconds
fn epoch(json: &Value, key: &str) -> Option<f64> {
    let value = json.get(key)?.as_f64()?;
    Some(if value > 1e11 { value / 1000. } else { value })
}

fn elapsed(json: &Value, from: &str, to: &str) -> Option<Duration> {
    // rounded to the millisecond, epoch seconds lose precision as f64
    let millis = ((epoch(json, to)? - epoch(json, from)?) * 1000.).round();
    (millis >= 0.).then(|| Duration::from_millis(millis as u64))
}

pub async fn run(
    client: &ClientWrapper,
    cli: &Args,
    record: &Record,
    print_to_console: bool,
) -> Result<TaskResult, anyhow::Error> {
    let start = Instant::now();
    let response = client.send_request(cli, record, print_to_console).await?;
    let submit = response.duration;
    let mut body = response.body;

    let id = match from_str::<Value>(&body) {
        Ok(json) => jq_string(&cli.task_id_jq, &json),
        Err(_) => Some(body.trim().to_string()),
    }
    .filter(|id| !id.is_empty())
    .ok_or_else(|| anyhow::anyhow!("no task id ({}) in response: {}", cli.task_id_jq, body))?;

    let url = cli.get_poll_url(&id);
    let mut headers = record.headers.clone();
    headers.remove(reqwest::header::CONTENT_TYPE);
    let interval = Duration::from_secs_f64(cli.poll_interval);
    let timeout = Duration::from_secs_f64(cli.poll_timeout);

    let mut polls = 0;
    let mut last_status = String::new();
    let mut last_error = String::new();
    loop {
        // the submit response may already be terminal
        if let Ok(json) = from_str::<Value>(&body) {
            let status = jq_string(&cli.status_jq, &json).unwrap_or_default();
            if print_to_console && status != last_status {
                println!("[{:>7.1}s] {}", start.elapsed().as_secs_f64(), body.trim());
            }
            let lower = status.to_lowercase();
            if SUCCESS_STATUSES.contains(&lower.as_str()) {
                return Ok(TaskResult {
                    id,
                    status,
                    duration: start.elapsed(),
                    submit,
                    polls,
                    queue: elapsed(&json, "created_at", "started_at"),
                    run: elapsed(&json, "started_at", "completed_at"),
                    server_latency: elapsed(&json, "created_at", "completed_at"),
                    body,
                });
            }
            if FAILURE_STATUSES.contains(&lower.as_str()) {
                let code = jq_string(".error.code", &json).unwrap_or(lower);
                return Err(failure(code, &id, format!("body: {}", body)));
            }
            last_status = status;
        }

        if start.elapsed() + interval > timeout {
            let detail = if last_error.is_empty() {
                String::new()
            } else {
                format!(", last poll error: {}", last_error)
            };
            return Err(failure(
                "poll_timeout",
                &id,
                format!("status: {} after {} polls{}", last_status, polls, detail),
            ));
        }
        tokio::time::sleep(interval).await;

        polls += 1;
        match client.get(&url, &headers).await {
            Ok((status, text)) if status.is_success() => body = text,
            // the task is gone or the request is wrong, retrying will not help
            Ok((status, text)) if status.is_client_error() && status.as_u16() != 429 => {
                return Err(failure(
                    format!("poll_http_{}", status.as_u16()),
                    &id,
                    format!("body: {}", text),
                ));
            }
            Ok((status, text)) => last_error = format!("{}, body: {}", status, text),
            Err(e) => last_error = format!("{:#}", e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_elapsed() {
        let json = json!({
            "created_at": 1796447473.319,
            "started_at": 1796447475.212,
            "completed_at": 1796447483404u64,
            "expires_at": null,
        });
        assert_eq!(
            elapsed(&json, "created_at", "started_at")
                .unwrap()
                .as_millis(),
            1893
        );
        // milliseconds
        assert_eq!(
            elapsed(&json, "started_at", "completed_at")
                .unwrap()
                .as_millis(),
            8192
        );
        assert_eq!(elapsed(&json, "created_at", "expires_at"), None);
        assert_eq!(elapsed(&json, "created_at", "missing"), None);
        // negative
        assert_eq!(elapsed(&json, "started_at", "created_at"), None);
    }

    #[test]
    fn test_jq_string() {
        let json = json!({"id": 42, "status": "queued", "error": null});
        assert_eq!(jq_string(".id", &json), Some("42".to_string()));
        assert_eq!(jq_string(".status", &json), Some("queued".to_string()));
        assert_eq!(jq_string(".error.code", &json), None);
    }
}
