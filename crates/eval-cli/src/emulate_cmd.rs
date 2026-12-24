//! `ceval emulate`: mounts `eval_sim::GitHubSim` on localhost via `axum`
//! with full `vercel-labs/emulate` flag compatibility and `/_emulate/*` control plane.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::Router;
use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use clap::Args;
use eval_core::keys::ContentHash;
use eval_drivers::git_pack::{DEFAULT_MAX_DIFF_BYTES, compute_git_diff_files};
use eval_drivers::store::read_file_bounded;
use eval_sim::config::{EmulateConfig, PullSeed, RepoSeed, load_config_auto};
use eval_sim::github::{GitHubSim, HttpMethod, SimRequest};
use tokio::net::TcpListener;

/// CLI arguments for `ceval emulate`.
#[derive(Debug, Args)]
pub(crate) struct EmulateArgs {
    /// Target emulated service (currently `github`).
    #[arg(long, default_value = "github")]
    pub service: String,
    /// Local port to bind (`0` selects an OS-assigned ephemeral port).
    #[arg(long, default_value_t = 4000)]
    pub port: u16,
    /// Bind host address (defaults to localhost loopback).
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Explicitly allow binding to a non-loopback interface (unsafe on untrusted networks).
    #[arg(long, default_value_t = false)]
    pub allow_non_loopback: bool,
    /// YAML or JSON seed file (`vercel-labs/emulate` flat or structured layout).
    #[arg(long)]
    pub seed: Option<PathBuf>,
    /// Alias for `--seed` matching `vercel-labs/emulate --config`.
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Optional ISO-8601 temporal cutoff hiding post-cutoff events and reopening post-cutoff closes.
    #[arg(long)]
    pub cutoff: Option<String>,
    /// Optional local git repository used to inject real unified diff patches into a pull request.
    #[arg(long = "repo-dir", alias = "diff-repo")]
    pub repo_dir: Option<PathBuf>,
    /// Base git revision when `--repo-dir` is supplied.
    #[arg(long = "base", alias = "diff-base", default_value = "HEAD~1")]
    pub base: String,
    /// Head git revision when `--repo-dir` is supplied.
    #[arg(long = "head", alias = "diff-head", default_value = "HEAD")]
    pub head: String,
    /// Pull request number receiving injected git diff files (defaults to `1`).
    #[arg(long, default_value_t = 1)]
    pub diff_pr: u64,
    /// Emit startup banner as structured JSON.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone)]
struct AppState {
    sim: Arc<Mutex<GitHubSim>>,
}

const MAX_CONFIG_BYTES: u64 = 16 * 1024 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Executes `ceval emulate`.
///
/// # Errors
/// Returns an error if configuration loading, diff injection, or TCP binding fails.
pub(crate) async fn run(args: EmulateArgs) -> Result<(), String> {
    let start = Instant::now();
    if !args.service.eq_ignore_ascii_case("github") {
        return Err(format!(
            "unsupported --service '{}'; supported services: github",
            args.service
        ));
    }

    if !args.allow_non_loopback && !is_loopback_host(&args.host) {
        return Err(format!(
            "refusing to bind non-loopback host '{}'; pass --allow-non-loopback to override",
            args.host
        ));
    }

    let config_path = args.seed.as_ref().or(args.config.as_ref());
    let mut cfg = if let Some(path) = config_path {
        let bytes = read_file_bounded(path, MAX_CONFIG_BYTES).map_err(|e| e.to_string())?;
        let raw = String::from_utf8(bytes)
            .map_err(|e| format!("config file {} is not UTF-8: {e}", path.display()))?;
        load_config_auto(&raw).map_err(|e| e.to_string())?
    } else {
        EmulateConfig::default()
    };

    if let Some(cutoff) = args.cutoff {
        cfg.cutoff = Some(cutoff);
    }

    if let Some(repo_dir) = &args.repo_dir {
        let files =
            compute_git_diff_files(repo_dir, &args.base, &args.head, DEFAULT_MAX_DIFF_BYTES)
                .await
                .map_err(|e| e.to_string())?;
        inject_diff_files(&mut cfg, args.diff_pr, &args.base, &args.head, files);
    }

    let bind_addr = format_bind_addr(&args.host, args.port);
    let listener = TcpListener::bind(&bind_addr)
        .await
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed reading local addr: {e}"))?;
    let url = format_http_url(local_addr);

    cfg.port = local_addr.port();
    cfg.base_url.clone_from(&url);

    let sim = GitHubSim::from_config(cfg).map_err(|e| e.to_string())?;
    let state_hash = sim.state_hash();
    let app_state = AppState {
        sim: Arc::new(Mutex::new(sim)),
    };

    let app = Router::new()
        .fallback(handle_sim_http)
        .with_state(app_state);

    let startup_ms = start.elapsed().as_secs_f64() * 1_000.0;
    if args.json {
        let banner = serde_json::json!({
            "service": "github",
            "url": url,
            "port": local_addr.port(),
            "startup_ms": startup_ms,
            "state_hash": state_hash.as_str(),
        });
        crate::output::write_stdout_line(&banner.to_string());
    } else {
        crate::output::write_stdout_line(&format!(
            "ceval emulate [github] listening on {url} (startup {startup_ms:.2}ms, state_hash={state_hash})"
        ));
    }
    let _ = std::io::stdout().flush();

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| format!("emulate HTTP server failed: {e}"))
}

/// Running ephemeral local `GitHubSim` bound on `127.0.0.1:0` for single-trial isolation.
#[derive(Debug)]
pub(crate) struct EphemeralGitHubSim {
    pub url: String,
    sim: Arc<Mutex<GitHubSim>>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
}

impl EphemeralGitHubSim {
    /// Returns the deterministic SHA-256 hash of the simulator's current state.
    pub(crate) fn state_hash(&self) -> Result<ContentHash, String> {
        let guard = self
            .sim
            .lock()
            .map_err(|_| "simulator lock poisoned".to_owned())?;
        Ok(guard.state_hash())
    }

    /// Gracefully stops the background HTTP server and returns the final state hash.
    pub(crate) async fn shutdown(mut self) -> Result<ContentHash, String> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.handle.await;
        let guard = self
            .sim
            .lock()
            .map_err(|_| "simulator lock poisoned".to_owned())?;
        Ok(guard.state_hash())
    }
}

/// Spawns an ephemeral local `GitHubSim` on `127.0.0.1:0` with optional seed config and real git diff.
pub(crate) async fn spawn_ephemeral_sim(
    seed_path: Option<&std::path::Path>,
    diff_repo: Option<(&std::path::Path, &str, &str)>,
) -> Result<EphemeralGitHubSim, String> {
    let mut cfg = if let Some(path) = seed_path {
        let bytes = read_file_bounded(path, MAX_CONFIG_BYTES).map_err(|e| e.to_string())?;
        let raw = String::from_utf8(bytes)
            .map_err(|e| format!("config file {} is not UTF-8: {e}", path.display()))?;
        load_config_auto(&raw).map_err(|e| e.to_string())?
    } else {
        EmulateConfig::default()
    };

    if let Some((repo_dir, base_ref, head_ref)) = diff_repo {
        let files = compute_git_diff_files(repo_dir, base_ref, head_ref, DEFAULT_MAX_DIFF_BYTES)
            .await
            .map_err(|e| e.to_string())?;
        inject_diff_files(&mut cfg, 1, base_ref, head_ref, files);
    }

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("failed to bind ephemeral GitHubSim: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed reading ephemeral local addr: {e}"))?;
    let url = format_http_url(local_addr);

    cfg.port = local_addr.port();
    cfg.base_url.clone_from(&url);

    let sim = Arc::new(Mutex::new(
        GitHubSim::from_config(cfg).map_err(|e| e.to_string())?,
    ));
    let app = Router::new()
        .fallback(handle_sim_http)
        .with_state(AppState {
            sim: Arc::clone(&sim),
        });

    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            })
            .await;
    });

    Ok(EphemeralGitHubSim {
        url,
        sim,
        shutdown_tx: Some(shutdown_tx),
        handle,
    })
}

fn format_bind_addr(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    let stripped = trimmed.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = stripped.parse::<IpAddr>() {
        SocketAddr::new(ip, port).to_string()
    } else {
        format!("{trimmed}:{port}")
    }
}

fn format_http_url(addr: SocketAddr) -> String {
    if addr.ip().is_ipv6() {
        format!("http://[{}]:{}", addr.ip(), addr.port())
    } else {
        format!("http://{}:{}", addr.ip(), addr.port())
    }
}

fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn inject_diff_files(
    cfg: &mut EmulateConfig,
    pr_number: u64,
    base_ref: &str,
    head_ref: &str,
    files: Vec<eval_sim::config::PullFileSeed>,
) {
    let target_idx = cfg
        .seed
        .pulls
        .iter()
        .position(|p| p.number == Some(pr_number))
        .or_else(|| (!cfg.seed.pulls.is_empty()).then_some(0));
    if let Some(idx) = target_idx
        && let Some(pull) = cfg.seed.pulls.get_mut(idx)
    {
        pull.files = files;
        return;
    }

    let (owner, name) = if let Some(repo) = cfg.seed.repositories.first() {
        if let Some(full) = &repo.full_name
            && let Some((o, n)) = full.split_once('/')
        {
            (o.to_owned(), n.to_owned())
        } else {
            (
                repo.owner.clone().unwrap_or_else(|| "local".to_owned()),
                repo.name.clone().unwrap_or_else(|| "repo".to_owned()),
            )
        }
    } else {
        cfg.seed.repositories.push(RepoSeed {
            owner: Some("local".to_owned()),
            name: Some("repo".to_owned()),
            full_name: Some("local/repo".to_owned()),
            description: Some("Local git diff repository".to_owned()),
            private: false,
            default_branch: "main".to_owned(),
            branches: BTreeMap::new(),
            files: BTreeMap::new(),
        });
        ("local".to_owned(), "repo".to_owned())
    };

    cfg.seed.pulls.push(PullSeed {
        repo: Some(format!("{owner}/{name}")),
        owner: Some(owner),
        name: Some(name),
        number: Some(pr_number),
        title: format!("Diff {base_ref}..{head_ref}"),
        body: "Precomputed real git diff injected by ceval emulate.".to_owned(),
        state: "open".to_owned(),
        draft: false,
        user: Some("admin".to_owned()),
        head: head_ref.to_owned(),
        base: base_ref.to_owned(),
        head_sha: None,
        base_sha: None,
        labels: Vec::new(),
        files,
        comments: Vec::new(),
        reviews: Vec::new(),
        created_at: None,
        updated_at: None,
        closed_at: None,
        merged_at: None,
    });
}

async fn handle_sim_http(State(state): State<AppState>, req: Request) -> Response {
    let Some(method) = map_http_method(req.method()) else {
        return plain_error(StatusCode::METHOD_NOT_ALLOWED, "method not supported");
    };
    let path = req.uri().path().to_owned();
    let query = parse_query_string(req.uri().query());

    let mut headers = BTreeMap::new();
    for (name, val) in req.headers() {
        if let Ok(text) = val.to_str() {
            headers.insert(name.as_str().to_owned(), text.to_owned());
        }
    }

    let Ok(body_bytes) = to_bytes(req.into_body(), MAX_REQUEST_BODY_BYTES).await else {
        return plain_error(StatusCode::PAYLOAD_TOO_LARGE, "request body exceeds 8 MiB");
    };

    let sim_req = SimRequest {
        method,
        path,
        query,
        headers,
        body: if body_bytes.is_empty() {
            None
        } else {
            Some(body_bytes.to_vec())
        },
    };

    let sim_resp = {
        let Ok(mut guard) = state.sim.lock() else {
            return plain_error(StatusCode::INTERNAL_SERVER_ERROR, "simulator lock poisoned");
        };
        guard.handle(sim_req)
    };

    let status = StatusCode::from_u16(sim_resp.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut builder = Response::builder().status(status);
    for (k, v) in &sim_resp.headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(name, val);
        }
    }
    builder
        .body(Body::from(sim_resp.body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

const fn map_http_method(method: &Method) -> Option<HttpMethod> {
    match *method {
        Method::GET => Some(HttpMethod::Get),
        Method::POST => Some(HttpMethod::Post),
        Method::PATCH => Some(HttpMethod::Patch),
        Method::PUT => Some(HttpMethod::Put),
        Method::DELETE => Some(HttpMethod::Delete),
        _ => None,
    }
}

fn parse_query_string(raw: Option<&str>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Some(query) = raw else {
        return map;
    };
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'%'
            && let (Some(&hi), Some(&lo)) = (
                bytes.get(i.saturating_add(1)),
                bytes.get(i.saturating_add(2)),
            )
            && let (Some(h), Some(l)) = (hex_nibble(hi), hex_nibble(lo))
        {
            out.push((h << 4) | l);
            i = i.saturating_add(3);
            continue;
        }
        if b == b'+' {
            out.push(b' ');
        } else {
            out.push(b);
        }
        i = i.saturating_add(1);
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b.saturating_sub(b'0')),
        b'a'..=b'f' => Some(b.saturating_sub(b'a').saturating_add(10)),
        b'A'..=b'F' => Some(b.saturating_sub(b'A').saturating_add(10)),
        _ => None,
    }
}

fn plain_error(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::json!({ "message": msg }).to_string();
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, Ipv6Addr};

    use super::*;

    #[test]
    fn ipv6_and_ipv4_bind_and_url_formatting() {
        assert_eq!(format_bind_addr("::1", 4000), "[::1]:4000");
        assert_eq!(format_bind_addr("[::1]", 4000), "[::1]:4000");
        assert_eq!(format_bind_addr("127.0.0.1", 4000), "127.0.0.1:4000");
        assert_eq!(format_bind_addr("localhost", 4000), "localhost:4000");

        let v6 = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 4000);
        let v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 4000);
        assert_eq!(format_http_url(v6), "http://[::1]:4000");
        assert_eq!(format_http_url(v4), "http://127.0.0.1:4000");
    }
}
