//! Issue, comment, and search endpoint handlers for [`GitHubSim`].

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::time::parse_iso8601_ms;

use super::pulls::{project_pull, pull_as_issue_json};
use super::{
    AuthContext, GitHubSim, SimComment, SimIssue, SimRepo, SimResponse, error_response,
    json_response, paginated_json_response, parse_json_body, parse_pagination, repo_key,
    slice_page, timestamp_visible,
};

#[derive(Debug, Deserialize)]
struct CreateIssueBody {
    title: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    labels: Vec<String>,
    #[serde(default)]
    assignees: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct PatchIssueBody {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    labels: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct CreateCommentBody {
    body: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    line: Option<u32>,
    #[serde(default)]
    commit_id: Option<String>,
}

#[derive(Debug, Default)]
struct SearchFilters {
    repo: Option<String>,
    kind: Option<String>,
    state: Option<String>,
    author: Option<String>,
    labels: Vec<String>,
    terms: Vec<String>,
}

impl GitHubSim {
    pub(super) fn handle_list_issues(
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
        let label_filter: Vec<&str> = query
            .get("labels")
            .map(|raw| {
                raw.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        let mut items: Vec<serde_json::Value> = Vec::new();
        for issue in repo.issues.values() {
            let Some(projected) = project_issue(issue, self.cutoff_ms) else {
                continue;
            };
            if state_filter != "all" && projected.state != state_filter {
                continue;
            }
            if !label_filter
                .iter()
                .all(|needed| projected.labels.iter().any(|lbl| lbl == needed))
            {
                continue;
            }
            items.push(issue_to_json(&projected, repo, &self.base_url));
        }

        let pag = parse_pagination(query);
        paginated_json_response(&items, pag, &self.base_url, path, query)
    }

    pub(super) fn handle_create_issue(
        &mut self,
        owner: &str,
        name: &str,
        body: Option<&[u8]>,
        auth: &AuthContext,
    ) -> SimResponse {
        let Some(payload) = parse_json_body::<CreateIssueBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        if payload.title.trim().is_empty() {
            return error_response(422, "Validation Failed: title is required");
        }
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
        let issue = SimIssue {
            id,
            number,
            title: payload.title,
            body: payload.body,
            state: "open".to_owned(),
            user: auth.principal.clone(),
            labels: payload.labels,
            assignees: payload.assignees,
            created_at: now.clone(),
            updated_at: now,
            closed_at: None,
        };
        let rendered = issue_to_json(&issue, repo, &self.base_url);
        repo.issues.insert(number, issue);
        json_response(201, &rendered)
    }

    pub(super) fn handle_get_issue(&self, owner: &str, name: &str, raw_num: &str) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        if let Some(issue) = repo.issues.get(&number) {
            let Some(projected) = project_issue(issue, self.cutoff_ms) else {
                return error_response(404, "Not Found");
            };
            return json_response(200, &issue_to_json(&projected, repo, &self.base_url));
        }
        if let Some(pull) = repo.pulls.get(&number) {
            let Some(projected) = project_pull(pull, self.cutoff_ms) else {
                return error_response(404, "Not Found");
            };
            return json_response(200, &pull_as_issue_json(&projected, repo, &self.base_url));
        }
        error_response(404, "Not Found")
    }

    pub(super) fn handle_patch_issue(
        &mut self,
        owner: &str,
        name: &str,
        raw_num: &str,
        body: Option<&[u8]>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(payload) = parse_json_body::<PatchIssueBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        let visible = self
            .repos
            .get(&key)
            .and_then(|repo| repo.issues.get(&number))
            .is_some_and(|issue| timestamp_visible(&issue.created_at, self.cutoff_ms));
        if !visible {
            return error_response(404, "Not Found");
        }
        let now = self.tick_iso();
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let Some(issue) = repo.issues.get_mut(&number) else {
            return error_response(404, "Not Found");
        };
        if let Some(title) = payload.title {
            issue.title = title;
        }
        if let Some(text) = payload.body {
            issue.body = text;
        }
        if let Some(state) = payload.state {
            if state == "closed" && issue.state != "closed" {
                issue.closed_at = Some(now.clone());
            } else if state == "open" {
                issue.closed_at = None;
            }
            issue.state = state;
        }
        if let Some(labels) = payload.labels {
            issue.labels = labels;
        }
        issue.updated_at = now;
        let snapshot = issue.clone();
        json_response(200, &issue_to_json(&snapshot, repo, &self.base_url))
    }

    pub(super) fn handle_list_comments(
        &self,
        owner: &str,
        name: &str,
        raw_num: &str,
        pull_review_only: bool,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        if !self.entity_visible(repo, number) {
            return error_response(404, "Not Found");
        }

        let items: Vec<serde_json::Value> = repo
            .comments
            .iter()
            .filter(|c| c.issue_number == number)
            .filter(|c| !pull_review_only || c.is_pull_review_comment || c.path.is_some())
            .filter(|c| timestamp_visible(&c.created_at, self.cutoff_ms))
            .map(comment_to_json)
            .collect();

        let pag = parse_pagination(query);
        paginated_json_response(&items, pag, &self.base_url, path, query)
    }

    pub(super) fn handle_create_comment(
        &mut self,
        owner: &str,
        name: &str,
        raw_num: &str,
        is_pull_review_comment: bool,
        body: Option<&[u8]>,
        auth: &AuthContext,
    ) -> SimResponse {
        let Ok(number) = raw_num.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(payload) = parse_json_body::<CreateCommentBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        let exists = self
            .repos
            .get(&key)
            .is_some_and(|repo| self.entity_visible(repo, number));
        if !exists {
            return error_response(404, "Not Found");
        }
        let now = self.tick_iso();
        let id = self.alloc_id();
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let comment = SimComment {
            id,
            issue_number: number,
            is_pull_review_comment,
            user: auth.principal.clone(),
            body: payload.body,
            path: payload.path,
            line: payload.line,
            commit_id: payload.commit_id,
            created_at: now.clone(),
            updated_at: now,
        };
        let rendered = comment_to_json(&comment);
        repo.comments.push(comment);
        json_response(201, &rendered)
    }

    pub(super) fn handle_search_issues(
        &self,
        path: &str,
        query: &BTreeMap<String, String>,
    ) -> SimResponse {
        let raw_q = query.get("q").map_or("", String::as_str);
        let filters = parse_search_query(raw_q);
        let mut matches = Vec::new();

        for repo in self.repos.values() {
            if let Some(ref target_repo) = filters.repo
                && !repo.full_name.eq_ignore_ascii_case(target_repo)
            {
                continue;
            }
            if filters.kind.as_deref() != Some("pr") {
                for issue in repo.issues.values() {
                    let Some(projected) = project_issue(issue, self.cutoff_ms) else {
                        continue;
                    };
                    if search_matches_issue(
                        &filters,
                        &projected.state,
                        &projected.user,
                        &projected.labels,
                        &projected.title,
                        &projected.body,
                    ) {
                        matches.push(issue_to_json(&projected, repo, &self.base_url));
                    }
                }
            }
            if filters.kind.as_deref() != Some("issue") {
                for pull in repo.pulls.values() {
                    let Some(projected) = project_pull(pull, self.cutoff_ms) else {
                        continue;
                    };
                    if search_matches_issue(
                        &filters,
                        &projected.state,
                        &projected.user,
                        &projected.labels,
                        &projected.title,
                        &projected.body,
                    ) {
                        matches.push(pull_as_issue_json(&projected, repo, &self.base_url));
                    }
                }
            }
        }

        let pag = parse_pagination(query);
        let total_count = matches.len();
        let (slice, link) = slice_page(&matches, pag, &self.base_url, path, query);
        let mut resp = json_response(
            200,
            &serde_json::json!({
                "total_count": total_count,
                "incomplete_results": false,
                "items": slice,
            }),
        );
        if let Some(link_header) = link {
            resp.headers.insert("Link".to_owned(), link_header);
        }
        resp
    }
}

fn project_issue(issue: &SimIssue, cutoff_ms: Option<i64>) -> Option<SimIssue> {
    if !timestamp_visible(&issue.created_at, cutoff_ms) {
        return None;
    }
    let mut projected = issue.clone();
    if let (Some(cutoff), Some(closed_at)) = (cutoff_ms, issue.closed_at.as_deref())
        && parse_iso8601_ms(closed_at).is_ok_and(|closed_ms| closed_ms >= cutoff)
    {
        "open".clone_into(&mut projected.state);
        projected.closed_at = None;
    }
    Some(projected)
}

fn parse_search_query(raw: &str) -> SearchFilters {
    let mut filters = SearchFilters::default();
    for token in raw.split_whitespace() {
        if let Some(repo) = token.strip_prefix("repo:") {
            filters.repo = Some(repo.to_owned());
        } else if let Some(kind) = token.strip_prefix("is:") {
            match kind {
                "issue" | "pr" => filters.kind = Some(kind.to_owned()),
                "open" | "closed" => filters.state = Some(kind.to_owned()),
                _ => {}
            }
        } else if let Some(state) = token.strip_prefix("state:") {
            filters.state = Some(state.to_owned());
        } else if let Some(label) = token.strip_prefix("label:") {
            filters.labels.push(label.trim_matches('"').to_owned());
        } else if let Some(author) = token.strip_prefix("author:") {
            filters.author = Some(author.to_owned());
        } else {
            filters.terms.push(token.to_ascii_lowercase());
        }
    }
    filters
}

fn search_matches_issue(
    filters: &SearchFilters,
    state: &str,
    user: &str,
    labels: &[String],
    title: &str,
    body: &str,
) -> bool {
    if let Some(ref wanted_state) = filters.state
        && state != wanted_state
    {
        return false;
    }
    if let Some(ref wanted_author) = filters.author
        && !user.eq_ignore_ascii_case(wanted_author)
    {
        return false;
    }
    if !filters
        .labels
        .iter()
        .all(|needed| labels.iter().any(|lbl| lbl.eq_ignore_ascii_case(needed)))
    {
        return false;
    }
    let haystack = format!("{title}\n{body}").to_ascii_lowercase();
    filters.terms.iter().all(|term| haystack.contains(term))
}

fn issue_to_json(issue: &SimIssue, repo: &SimRepo, base_url: &str) -> serde_json::Value {
    let labels: Vec<serde_json::Value> = issue
        .labels
        .iter()
        .map(|lbl| serde_json::json!({ "name": lbl }))
        .collect();
    serde_json::json!({
        "id": issue.id,
        "number": issue.number,
        "title": issue.title,
        "body": issue.body,
        "state": issue.state,
        "user": { "login": issue.user },
        "labels": labels,
        "assignees": issue.assignees.iter().map(|u| serde_json::json!({ "login": u })).collect::<Vec<_>>(),
        "created_at": issue.created_at,
        "updated_at": issue.updated_at,
        "closed_at": issue.closed_at,
        "url": format!("{base_url}/repos/{}/issues/{}", repo.full_name, issue.number),
    })
}

fn comment_to_json(comment: &SimComment) -> serde_json::Value {
    let mut val = serde_json::json!({
        "id": comment.id,
        "body": comment.body,
        "user": { "login": comment.user },
        "created_at": comment.created_at,
        "updated_at": comment.updated_at,
    });
    if let Some(map) = val.as_object_mut() {
        if let Some(path) = &comment.path {
            map.insert("path".to_owned(), serde_json::Value::String(path.clone()));
        }
        if let Some(line) = comment.line {
            map.insert("line".to_owned(), serde_json::Value::from(line));
        }
        if let Some(commit_id) = &comment.commit_id {
            map.insert(
                "commit_id".to_owned(),
                serde_json::Value::String(commit_id.clone()),
            );
        }
    }
    val
}
