use clap::{ArgGroup, Parser};
use reqwest::Method;
use std::path::PathBuf;

/// lmbench data directory: ~/.lmbench
pub fn lmbench_home() -> PathBuf {
    std::env::home_dir().unwrap_or_default().join(".lmbench")
}

/// A curl-like tool for interacting with LLMs
#[derive(Parser, Debug, Clone)]
#[command(version, about, long_about = None, term_width = 160)]
#[command(group(
    ArgGroup::new("body_group")
        .args(["data", "data_raw", "data_urlencoded"]),
))]
#[command(group(
    ArgGroup::new("form_group")
        .args(["form", "form_string"])
        .conflicts_with("body_group")
        .multiple(true),
))]
pub struct Args {
    /// Async task mode: submit a task, then poll it until completed or failed
    #[arg(long = "async")]
    pub(crate) async_task: bool,

    /// Concurrent clients
    #[arg(short, long, default_value_t = 1)]
    pub(crate) clients: u32,

    /// Maximum time allowed for connection
    #[arg(long, value_name = "SECONDS", default_value_t = 60)]
    pub(crate) connect_timeout: u64,

    /// Maximum time allowed for the entire request (including read)
    #[arg(long, value_name = "SECONDS", default_value_t = 300)]
    pub(crate) timeout: u64,

    /// HTTP POST data, '@' allowed
    #[arg(short, long)]
    pub(crate) data: Option<String>,

    /// HTTP POST data (no file)
    #[arg(long, value_name = "DATA")]
    pub(crate) data_raw: Option<String>,

    /// HTTP POST data url encoded
    #[arg(long, value_name = "DATA")]
    pub(crate) data_urlencoded: Option<String>,

    /// dataset directory
    #[arg(long, value_name = "DIRECTORY", conflicts_with_all = ["body_group", "form_group"])]
    pub(crate) dataset: Option<PathBuf>,

    /// Delay in millis for initial requests (e.g. 10 or rand(100, 200))
    #[arg(long, conflicts_with = "request_rate")]
    pub(crate) delay: Option<String>,

    /// Duration of the test in seconds
    #[arg(long)]
    pub(crate) duration: Option<u32>,

    /// Fails the benchmark if error_rate breaches
    #[arg(short, long, env = "ERROR_RATE", default_value_t = 0.)]
    pub error_rate: f64,

    /// extra parameters for json dataset
    #[arg(long)]
    pub(crate) extra_parameters: Option<String>,

    /// Specify HTTP multipart POST data, '@' allowed
    #[arg(short = 'F', long, value_name = "CONTENT")]
    pub(crate) form: Vec<String>,

    /// Specify HTTP multipart POST data (no file)
    #[arg(long, value_name = "STRING")]
    pub(crate) form_string: Vec<String>,

    /// Send the -d data with a HTTP GET
    #[arg(short = 'G', long)]
    pub(crate) get: bool,

    /// Pass custom header LINE to server
    #[arg(short = 'H', long, value_name = "LINE")]
    pub(crate) header: Vec<String>,

    /// jq expression for transfer input json to request payload
    #[arg(short, long, value_name = "EXPRESSION")]
    pub input_jq: Option<String>,

    /// jq expression to extract generated text from response
    #[arg(
        short = 'j',
        long,
        value_name = "EXPRESSION",
        conflicts_with = "server"
    )]
    pub output_jq: Option<String>,

    /// Minimum output tokens for a request to count towards OTPS/TPOT
    #[arg(long, value_name = "TOKENS", default_value_t = 32)]
    pub(crate) min_output_tokens: usize,

    /// model ID
    #[arg(short, long)]
    pub model_id: Option<String>,

    /// Per request OTPS floor, reported as otps_below_floor_ratio
    #[arg(long, value_name = "OTPS", default_value_t = 35.)]
    pub(crate) otps_floor: f64,

    /// Seconds between polls of an async task
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 1.,
        requires = "async_task"
    )]
    pub(crate) poll_interval: f64,

    /// Maximum seconds for an async task to finish, counted from its submit
    #[arg(
        long,
        value_name = "SECONDS",
        default_value_t = 600.,
        requires = "async_task"
    )]
    pub(crate) poll_timeout: f64,

    /// URL to poll an async task, {id} is replaced with the task id [default: <URL>/{id}]
    #[arg(long, value_name = "URL", requires = "async_task")]
    pub(crate) poll_url: Option<String>,

    /// Number of requests to perform (0 = run each dataset record once)
    #[arg(short = 'N', long, default_value_t = 1)]
    pub(crate) repeat: u32,

    /// Request rate in requests per second
    #[arg(long, value_name = "RATE", conflicts_with = "delay")]
    pub(crate) request_rate: Option<f64>,

    /// Output directory for per-request results (output.json)
    #[arg(short = 'o', long, value_name = "DIRECTORY", default_value_os_t = lmbench_home().join("output"))]
    pub output: PathBuf,

    /// Retry failed tasks
    #[arg(short, long, requires = "dataset")]
    pub retry_failed: bool,

    /// Silent mode
    #[arg(short, long)]
    pub(crate) silent: bool,

    /// Predefine server type (gemini/openai/anthropic/TGI)
    #[arg(long, value_name = "SERVER_TYPE", conflicts_with = "output_jq")]
    pub(crate) server: Option<String>,

    /// jq expression to extract the status from an async task response
    #[arg(
        long,
        value_name = "EXPRESSION",
        default_value = ".status",
        requires = "async_task"
    )]
    pub(crate) status_jq: String,

    /// jq expression to extract the task id from an async submit response
    #[arg(
        long,
        value_name = "EXPRESSION",
        default_value = ".id",
        requires = "async_task"
    )]
    pub(crate) task_id_jq: String,

    /// Output token per seconds
    #[arg(short, long)]
    pub(crate) tokens: bool,

    /// Make the operation more talkative
    #[arg(short, long)]
    pub(crate) verbose: bool,

    /// Specify request HTTP method to use
    #[arg(short = 'X', long, value_name = "METHOD")]
    pub(crate) request: Option<String>,

    /// http/https URL
    #[arg()]
    pub(crate) url: String,
}

impl Args {
    pub(crate) fn get_method(&self) -> Method {
        if let Some(method) = &self.request {
            return Method::from_bytes(method.as_bytes()).unwrap_or(Method::GET);
        }
        if self.get {
            return Method::GET;
        }
        if self.data.is_some()
            || self.data_raw.is_some()
            || self.data_urlencoded.is_some()
            || !self.form.is_empty()
            || !self.form_string.is_empty()
            || self.dataset.is_some()
        {
            return Method::POST;
        }
        Method::GET
    }

    pub(crate) fn get_poll_url(&self, id: &str) -> String {
        match &self.poll_url {
            Some(url) => url.replace("{id}", id),
            None => format!("{}/{}", self.url.trim_end_matches('/'), id),
        }
    }

    pub(crate) fn get_jq_for_text(&self, stream: bool) -> String {
        match self.server.as_deref() {
            Some("gemini") => {
                if self.url.contains("streamGenerateContent") {
                    r#"map(.candidates[].content.parts[].text) | join("")"#.to_string()
                } else {
                    ".candidates[] | .content.parts[].text".to_string()
                }
            }
            Some("openai") => {
                if stream {
                    // reasoning tokens count as output tokens
                    r#".choices[] | (.delta.reasoning_content // .delta.reasoning // "") + (.delta.content // "")"#.to_string()
                } else {
                    ".choices[] | .message.content".to_string()
                }
            }
            Some("anthropic") => {
                if stream {
                    ".delta.text".to_string()
                } else {
                    ".content[].text".to_string()
                }
            }
            Some("TGI") => {
                if stream {
                    ".token.text".to_string()
                } else {
                    ".generated_text".to_string()
                }
            }
            _ => {
                if let Some(jq) = self.output_jq.as_deref() {
                    jq.to_string()
                } else {
                    if stream {
                        ".token.text".to_string()
                    } else {
                        ".generated_text".to_string()
                    }
                }
            }
        }
    }

    pub(crate) fn get_jq_for_input_tokens(&self) -> Option<String> {
        match self.server.as_deref() {
            Some("gemini") => Some(".usageMetadata.promptTokenCount".to_string()),
            // anthropic input_tokens excludes cached tokens
            Some("anthropic") => Some(
                "(.usage // .message.usage) | (.input_tokens // 0) + (.cache_read_input_tokens // 0) + (.cache_creation_input_tokens // 0)"
                    .to_string(),
            ),
            Some("openai") => Some(".usage.prompt_tokens".to_string()),
            _ => None,
        }
    }

    pub(crate) fn get_jq_for_cached_tokens(&self) -> Option<String> {
        match self.server.as_deref() {
            Some("gemini") => Some(".usageMetadata.cachedContentTokenCount".to_string()),
            Some("anthropic") => {
                Some("(.usage // .message.usage).cache_read_input_tokens".to_string())
            }
            Some("openai") => Some(".usage.prompt_tokens_details.cached_tokens".to_string()),
            _ => None,
        }
    }

    pub(crate) fn get_jq_for_output_tokens(&self) -> Option<String> {
        match self.server.as_deref() {
            Some("gemini") => Some(".usageMetadata.candidatesTokenCount".to_string()),
            Some("anthropic") => Some(".usage.output_tokens".to_string()),
            Some("openai") => Some(".usage.completion_tokens".to_string()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::Method;

    fn default_args() -> Args {
        Args::parse_from(["lmbench", "https://localhost/generate"])
    }

    #[test]
    fn test_get_method() {
        let mut args = default_args();
        assert_eq!(args.get_method(), Method::GET);

        args.request = Some("POST".to_string());
        assert_eq!(args.get_method(), Method::POST);

        args.request = Some("PUT".to_string());
        assert_eq!(args.get_method(), Method::PUT);

        args.request = None;
        args.get = true;
        assert_eq!(args.get_method(), Method::GET);

        args.get = false;
        args.data = Some("data".to_string());
        assert_eq!(args.get_method(), Method::POST);

        args.data = None;
        args.data_raw = Some("data_raw".to_string());
        assert_eq!(args.get_method(), Method::POST);

        args.data_raw = None;
        args.data_urlencoded = Some("data_urlencoded".to_string());
        assert_eq!(args.get_method(), Method::POST);

        args.data_urlencoded = None;
        args.form = vec!["form".to_string()];
        assert_eq!(args.get_method(), Method::POST);

        args.form = vec![];
        args.form_string = vec!["form_string".to_string()];
        assert_eq!(args.get_method(), Method::POST);

        args.form_string = vec![];
        args.dataset = Some("dataset".into());
        assert_eq!(args.get_method(), Method::POST);
    }

    #[test]
    fn test_get_poll_url() {
        let mut args = Args::parse_from(["lmbench", "--async", "https://localhost/v1/videos/"]);
        assert_eq!(args.get_poll_url("abc"), "https://localhost/v1/videos/abc");

        args.poll_url = Some("https://localhost/tasks/{id}/status".to_string());
        assert_eq!(
            args.get_poll_url("abc"),
            "https://localhost/tasks/abc/status"
        );

        assert!(
            Args::try_parse_from(["lmbench", "--poll-interval", "5", "https://localhost"]).is_err()
        );
    }

    #[test]
    fn test_get_jq_for_text() {
        let mut args = default_args();

        // Test None case
        assert_eq!(args.get_jq_for_text(true), ".token.text");
        assert_eq!(args.get_jq_for_text(false), ".generated_text");

        // Test gemini
        args.server = Some("gemini".to_string());
        args.url = "https://host/streamGenerateContent".to_string();
        assert_eq!(
            args.get_jq_for_text(true),
            r#"map(.candidates[].content.parts[].text) | join("")"#
        );
        args.url = "https://host/generateContent".to_string();
        assert_eq!(
            args.get_jq_for_text(false),
            ".candidates[] | .content.parts[].text"
        );

        // Test openai
        args.server = Some("openai".to_string());
        assert_eq!(
            args.get_jq_for_text(true),
            r#".choices[] | (.delta.reasoning_content // .delta.reasoning // "") + (.delta.content // "")"#
        );
        assert_eq!(args.get_jq_for_text(false), ".choices[] | .message.content");

        // Test anthropic
        args.server = Some("anthropic".to_string());
        assert_eq!(args.get_jq_for_text(true), ".delta.text");
        assert_eq!(args.get_jq_for_text(false), ".content[].text");

        // Test TGI
        args.server = Some("TGI".to_string());
        assert_eq!(args.get_jq_for_text(true), ".token.text");
        assert_eq!(args.get_jq_for_text(false), ".generated_text");

        // Test output_jq expression
        args.server = None;
        args.output_jq = Some(".foo.bar".to_string());
        assert_eq!(args.get_jq_for_text(true), ".foo.bar");
        assert_eq!(args.get_jq_for_text(false), ".foo.bar");
    }

    #[test]
    fn test_get_jq_for_input_tokens() {
        let mut args = default_args();

        // Test None case
        assert_eq!(args.get_jq_for_input_tokens(), None);

        // Test gemini
        args.server = Some("gemini".to_string());
        assert_eq!(
            args.get_jq_for_input_tokens(),
            Some(".usageMetadata.promptTokenCount".to_string())
        );

        // Test openai
        args.server = Some("openai".to_string());
        assert_eq!(
            args.get_jq_for_input_tokens(),
            Some(".usage.prompt_tokens".to_string())
        );

        // Test anthropic
        args.server = Some("anthropic".to_string());
        assert!(
            args.get_jq_for_input_tokens()
                .unwrap()
                .contains("cache_read_input_tokens")
        );
    }

    #[test]
    fn test_get_jq_for_output_tokens() {
        let mut args = default_args();

        // Test None case
        assert_eq!(args.get_jq_for_output_tokens(), None);

        // Test gemini
        args.server = Some("gemini".to_string());
        assert_eq!(
            args.get_jq_for_output_tokens(),
            Some(".usageMetadata.candidatesTokenCount".to_string())
        );

        // Test openai
        args.server = Some("openai".to_string());
        assert_eq!(
            args.get_jq_for_output_tokens(),
            Some(".usage.completion_tokens".to_string())
        );

        // Test anthropic
        args.server = Some("anthropic".to_string());
        assert_eq!(
            args.get_jq_for_output_tokens(),
            Some(".usage.output_tokens".to_string())
        );

        // Test custom expression
        args.server = Some(".foo.bar".to_string());
        assert_eq!(args.get_jq_for_output_tokens(), None);
    }
}
