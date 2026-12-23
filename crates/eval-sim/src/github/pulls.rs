//! Pull request, diff, and review endpoint handlers for [`GitHubSim`].

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Deserialize;

use crate::config::PullFileSeed;
use crate::time::parse_iso8601_ms;

use super::store::convert_pull_file;
use super::{
    AuthContext, GitHubSim, SimPull, SimPullFile, SimRepo, SimResponse, SimReview, error_response,
    json_response, lookup_header, paginated_json_response, parse_json_body, parse_pagination,
    repo_key, synthetic_sha, timestamp_visible,
};

#[derive(Debug, Deserialize)]
struct CreatePullBody {
    title: String,
    #[serde(default)]
    body: String,
    head: String,
    base: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    files: Vec<PullFileSeed>,
}

#[derive(Debug, Deserialize)]
struct PatchPullBody {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    state: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateReviewBody {
    #[serde(default)]
    body: String,
    #[serde(default = "default_commented")]
    event: String,
    #[serde(default)]
    commit_id: Option<String>,
}

impl GitHubSim {
    pub(super) fn handle_list_pulls(
        &self,
        owner: &str,
        name: &str,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> SimResponse {
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let state_filter = query.get("state").map_or("open", String::as_str);
        let head_filter = query.get("head").map(String::as_str);
        let base_filter = query.get("base").map(String::as_str);

        let mut items = Vec::new();
        for pull in repo.pulls.values() {
            let Some(projected) = project_pull(pull, self.cutoff_ms) else {
                continue;
            };
            if state_filter != "all" && projected.state != state_filter {
                continue;
            }
            if let Some(head) = head_filter {
                let expected = head.rsplit(':').next().unwrap_or(head);
                if projected.head_ref != expected {
                    continue;
                }
            }
            if let Some(base) = base_filter
                && projected.base_ref != base
            {
                continue;
            }
            items.push(pull_to_json(&projected, repo, &self.base_url));
        }

        let pag = parse_pagination(query);
        paginated_json_response(&items, pag, &self.base_url, path, query)
    }

    pub(super) fn handle_create_pull(
        &mut self,
        owner: &str,
        name: &str,
        body: Option<&[u8]>,
        auth: &AuthContext,
    ) -> SimResponse {
        let Some(payload) = parse_json_body::<CreatePullBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        if !self.repos.contains_key(&key) {
            return error_response(404, "Not Found");
        }
        let now = self.tick_iso();
        let id = self.alloc_id();
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let number = repo.next_number;
        repo.next_number = repo.next_number.saturating_add(1);
        let head_sha = repo
            .branches
            .get(&payload.head)
            .cloned()
            .unwrap_or_else(|| synthetic_sha(&format!("{key}:head:{number}")));
        let base_sha = repo
            .branches
            .get(&payload.base)
            .cloned()
            .unwrap_or_else(|| synthetic_sha(&format!("{key}:base:{number}")));
        let files = payload.files.into_iter().map(convert_pull_file).collect();
        let pull = SimPull {
            id,
            number,
            title: payload.title,
            body: payload.body,
            state: "open".to_owned(),
            draft: payload.draft,
            user: auth.principal.clone(),
            head_ref: payload.head,
            head_sha,
            base_ref: payload.base,
            base_sha,
            labels: Vec::new(),
            files,
            created_at: now.clone(),
            updated_at: now,
            closed_at: None,
            merged_at: None,
        };
        let rendered = pull_to_json(&pull, repo, &self.base_url);
        repo.pulls.insert(number, pull);
        json_response(201, &rendered)
    }

    pub(super) fn handle_get_pull(
        &self,
        owner: &str,
        name: &str,
        raw_num: &str,
        headers: &BTreeMap<String, String>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let Some(pull) = repo.pulls.get(&number) else {
            return error_response(404, "Not Found");
        };
        let Some(projected) = project_pull(pull, self.cutoff_ms) else {
            return error_response(404, "Not Found");
        };

        if wants_unified_diff(headers) {
            let diff_text = render_unified_diff(&projected.files);
            let mut resp_headers = BTreeMap::new();
            resp_headers.insert(
                "Content-Type".to_owned(),
                "text/plain; charset=utf-8".to_owned(),
            );
            return SimResponse {
                status: 200,
                headers: resp_headers,
                body: diff_text.into_bytes(),
            };
        }

        json_response(200, &pull_to_json(&projected, repo, &self.base_url))
    }

    pub(super) fn handle_patch_pull(
        &mut self,
        owner: &str,
        name: &str,
        raw_num: &str,
        body: Option<&[u8]>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(payload) = parse_json_body::<PatchPullBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        let visible = self
            .repos
            .get(&key)
            .and_then(|repo| repo.pulls.get(&number))
            .is_some_and(|pull| timestamp_visible(&pull.created_at, self.cutoff_ms));
        if !visible {
            return error_response(404, "Not Found");
        }
        let now = self.tick_iso();
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let Some(pull) = repo.pulls.get_mut(&number) else {
            return error_response(404, "Not Found");
        };
        if let Some(title) = payload.title {
            pull.title = title;
        }
        if let Some(text) = payload.body {
            pull.body = text;
        }
        if let Some(state) = payload.state {
            if state == "closed" && pull.state != "closed" {
                pull.closed_at = Some(now.clone());
            } else if state == "open" {
                pull.closed_at = None;
                pull.merged_at = None;
            }
            pull.state = state;
        }
        pull.updated_at = now;
        let snapshot = pull.clone();
        json_response(200, &pull_to_json(&snapshot, repo, &self.base_url))
    }

    pub(super) fn handle_list_pull_files(
        &self,
        owner: &str,
        name: &str,
        raw_num: &str,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let Some(pull) = repo.pulls.get(&number) else {
            return error_response(404, "Not Found");
        };
        if !timestamp_visible(&pull.created_at, self.cutoff_ms) {
            return error_response(404, "Not Found");
        }
        let items: Vec<serde_json::Value> = pull
            .files
            .iter()
            .map(|file| {
                let mut obj = serde_json::json!({
                    "sha": file.sha,
                    "filename": file.filename,
                    "status": file.status,
                    "additions": file.additions,
                    "deletions": file.deletions,
                    "changes": file.changes,
                    "patch": file.patch,
                });
                if let Some(prev) = &file.previous_filename
                    && let Some(map) = obj.as_object_mut()
                {
                    map.insert(
                        "previous_filename".to_owned(),
                        serde_json::Value::String(prev.clone()),
                    );
                }
                obj
            })
            .collect();

        let pag = parse_pagination(query);
        paginated_json_response(&items, pag, &self.base_url, path, query)
    }

    pub(super) fn handle_list_reviews(
        &self,
        owner: &str,
        name: &str,
        raw_num: &str,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let Some(pull) = repo.pulls.get(&number) else {
            return error_response(404, "Not Found");
        };
        if !timestamp_visible(&pull.created_at, self.cutoff_ms) {
            return error_response(404, "Not Found");
        }
        let items: Vec<serde_json::Value> = repo
            .reviews
            .iter()
            .filter(|review| review.pull_number == number)
            .filter(|review| timestamp_visible(&review.submitted_at, self.cutoff_ms))
            .map(review_to_json)
            .collect();

        let pag = parse_pagination(query);
        paginated_json_response(&items, pag, &self.base_url, path, query)
    }

    pub(super) fn handle_create_review(
        &mut self,
        owner: &str,
        name: &str,
        raw_num: &str,
        body: Option<&[u8]>,
        auth: &AuthContext,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(payload) = parse_json_body::<CreateReviewBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        let head_sha = match self.repos.get(&key).and_then(|r| r.pulls.get(&number)) {
            Some(pull) if timestamp_visible(&pull.created_at, self.cutoff_ms) => {
                pull.head_sha.clone()
            }
            _ => return error_response(404, "Not Found"),
        };
        let now = self.tick_iso();
        let id = self.alloc_id();
        let state = normalize_review_event(&payload.event);
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let review = SimReview {
            id,
            pull_number: number,
            user: auth.principal.clone(),
            body: payload.body,
            state,
            commit_id: payload.commit_id.unwrap_or(head_sha),
            submitted_at: now,
        };
        let rendered = review_to_json(&review);
        repo.reviews.push(review);
        json_response(200, &rendered)
    }
}

pub(super) fn project_pull(pull: &SimPull, cutoff_ms: Option<i64>) -> Option<SimPull> {
    if !timestamp_visible(&pull.created_at, cutoff_ms) {
        return None;
    }
    let mut projected = pull.clone();
    if let Some(cutoff) = cutoff_ms {
        if let Some(closed_at) = pull.closed_at.as_deref()
            && parse_iso8601_ms(closed_at).is_ok_and(|closed_ms| closed_ms >= cutoff)
        {
            "open".clone_into(&mut projected.state);
            projected.closed_at = None;
        }
        if let Some(merged_at) = pull.merged_at.as_deref()
            && parse_iso8601_ms(merged_at).is_ok_and(|merged_ms| merged_ms >= cutoff)
        {
            projected.merged_at = None;
        }
    }
    Some(projected)
}

pub(super) fn pull_as_issue_json(
    pull: &SimPull,
    repo: &SimRepo,
    base_url: &str,
) -> serde_json::Value {
    let labels: Vec<serde_json::Value> = pull
        .labels
        .iter()
        .map(|lbl| serde_json::json!({ "name": lbl }))
        .collect();
    serde_json::json!({
        "id": pull.id,
        "number": pull.number,
        "title": pull.title,
        "body": pull.body,
        "state": pull.state,
        "user": { "login": pull.user },
        "labels": labels,
        "created_at": pull.created_at,
        "updated_at": pull.updated_at,
        "closed_at": pull.closed_at,
        "pull_request": {
            "url": format!("{base_url}/repos/{}/pulls/{}", repo.full_name, pull.number),
            "diff_url": format!("{base_url}/repos/{}/pulls/{}.diff", repo.full_name, pull.number),
        },
        "url": format!("{base_url}/repos/{}/issues/{}", repo.full_name, pull.number),
    })
}

pub(super) fn normalize_review_event(event: &str) -> String {
    match event.to_ascii_uppercase().as_str() {
        "APPROVE" | "APPROVED" => "APPROVED".to_owned(),
        "REQUEST_CHANGES" | "CHANGES_REQUESTED" => "CHANGES_REQUESTED".to_owned(),
        _ => "COMMENTED".to_owned(),
    }
}

fn pull_to_json(pull: &SimPull, repo: &SimRepo, base_url: &str) -> serde_json::Value {
    let labels: Vec<serde_json::Value> = pull
        .labels
        .iter()
        .map(|lbl| serde_json::json!({ "name": lbl }))
        .collect();
    serde_json::json!({
        "id": pull.id,
        "number": pull.number,
        "title": pull.title,
        "body": pull.body,
        "state": pull.state,
        "draft": pull.draft,
        "user": { "login": pull.user },
        "labels": labels,
        "head": { "ref": pull.head_ref, "sha": pull.head_sha },
        "base": { "ref": pull.base_ref, "sha": pull.base_sha },
        "created_at": pull.created_at,
        "updated_at": pull.updated_at,
        "closed_at": pull.closed_at,
        "merged_at": pull.merged_at,
        "url": format!("{base_url}/repos/{}/pulls/{}", repo.full_name, pull.number),
        "diff_url": format!("{base_url}/repos/{}/pulls/{}.diff", repo.full_name, pull.number),
    })
}

fn review_to_json(review: &SimReview) -> serde_json::Value {
    serde_json::json!({
        "id": review.id,
        "user": { "login": review.user },
        "body": review.body,
        "state": review.state,
        "commit_id": review.commit_id,
        "submitted_at": review.submitted_at,
    })
}

fn render_unified_diff(files: &[SimPullFile]) -> String {
    let mut out = String::new();
    for file in files {
        let prev = file.previous_filename.as_deref().unwrap_or(&file.filename);
        let _ = writeln!(out, "diff --git a/{prev} b/{}", file.filename);
        match file.status.as_str() {
            "added" => {
                out.push_str("--- /dev/null\n");
                let _ = writeln!(out, "+++ b/{}", file.filename);
            }
            "removed" => {
                let _ = writeln!(out, "--- a/{prev}");
                out.push_str("+++ /dev/null\n");
            }
            _ => {
                let _ = writeln!(out, "--- a/{prev}");
                let _ = writeln!(out, "+++ b/{}", file.filename);
            }
        }
        if !file.patch.is_empty() {
            out.push_str(&file.patch);
            if !file.patch.ends_with('\n') {
                out.push('\n');
            }
        }
    }
    out
}

fn wants_unified_diff(headers: &BTreeMap<String, String>) -> bool {
    lookup_header(headers, "accept").is_some_and(|accept| {
        accept.contains("application/vnd.github.diff")
            || accept.contains("application/vnd.github.v3.diff")
    })
}

fn default_commented() -> String {
    "COMMENT".to_owned()
}
