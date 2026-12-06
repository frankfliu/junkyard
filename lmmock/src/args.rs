use clap::Parser;

#[derive(Parser, Debug, Clone)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    #[arg(short, long, default_value_t = false)]
    pub pretty: bool,

    /// Folder to store captured requests
    #[arg(short, long)]
    pub output: Option<String>,

    /// JSONL file containing mock generated content
    #[arg(short, long)]
    pub responses: Option<String>,

    /// Simulated generation time for /v1/videos jobs, in seconds
    #[arg(long, default_value_t = 10.0)]
    pub video_latency: f64,

    /// MP4 file to serve from /v1/videos/{id}/content (defaults to a stub)
    #[arg(long)]
    pub video_file: Option<String>,
}
