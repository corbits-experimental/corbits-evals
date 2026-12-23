//! Check-run endpoint handlers for [`GitHubSim`].

use serde::Deserialize;

use super::{
    GitHubSim, SimCheckRun, SimResponse, error_response, json_response, parse_json_body, repo_key,
};

#[derive(Debug, Deserialize)]
struct CreateCheckRunBody {
    name: String,
    head_sha: String,
    #[serde(default = "default_queued")]
    status: String,
    #[serde(default)]
    conclusion: Option<String>,
    #[serde(default)]
    output: Option<CheckRunOutputBody>,
}

#[derive(Debug, Deserialize)]
struct PatchCheckRunBody {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    conclusion: Option<String>,
    #[serde(default)]
    output: Option<CheckRunOutputBody>,
}

#[derive(Debug, Deserialize)]
struct CheckRunOutputBody {
    #[serde(default)]
    summary: Option<String>,
}

impl GitHubSim {
    pub(super) fn handle_list_check_runs(
        &self,
        owner: &str,
        name: &str,
        git_ref: &str,
    ) -> SimResponse {
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let resolved_sha = repo.branches.get(git_ref).map_or(git_ref, String::as_str);
        let runs: Vec<serde_json::Value> = repo
            .check_runs
            .values()
            .filter(|run| run.head_sha == resolved_sha || run.head_sha == git_ref)
            .map(check_run_to_json)
            .collect();
        json_response(
            200,
            &serde_json::json!({
                "total_count": runs.len(),
                "check_runs": runs,
            }),
        )
    }

    pub(super) fn handle_create_check_run(
        &mut self,
        owner: &str,
        name: &str,
        body: Option<&[u8]>,
    ) -> SimResponse {
        let Some(payload) = parse_json_body::<CreateCheckRunBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        if !self.repos.contains_key(&key) {
            return error_response(404, "Not Found");
        }
        let now = self.tick_iso();
        let id = self.alloc_id();
        let completed_at = if payload.status == "completed" {
            Some(now.clone())
        } else {
            None
        };
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let run = SimCheckRun {
            id,
            name: payload.name,
            head_sha: payload.head_sha,
            status: payload.status,
            conclusion: payload.conclusion,
            summary: payload.output.and_then(|o| o.summary),
            started_at: now,
            completed_at,
        };
        let rendered = check_run_to_json(&run);
        repo.check_runs.insert(id, run);
        json_response(201, &rendered)
    }

    pub(super) fn handle_get_check_run(
        &self,
        owner: &str,
        name: &str,
        raw_id: &str,
    ) -> SimResponse {
        let Ok(id) = raw_id.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        let Some(run) = repo.check_runs.get(&id) else {
            return error_response(404, "Not Found");
        };
        json_response(200, &check_run_to_json(run))
    }

    pub(super) fn handle_patch_check_run(
        &mut self,
        owner: &str,
        name: &str,
        raw_id: &str,
        body: Option<&[u8]>,
    ) -> SimResponse {
        let Ok(id) = raw_id.parse::<u64>() else {
            return error_response(404, "Not Found");
        };
        let Some(payload) = parse_json_body::<PatchCheckRunBody>(body) else {
            return error_response(422, "Validation Failed");
        };
        let key = repo_key(owner, name);
        let now = self.tick_iso();
        let Some(repo) = self.repos.get_mut(&key) else {
            return error_response(404, "Not Found");
        };
        let Some(run) = repo.check_runs.get_mut(&id) else {
            return error_response(404, "Not Found");
        };
        if let Some(status) = payload.status {
            if status == "completed" && run.completed_at.is_none() {
                run.completed_at = Some(now);
            }
            run.status = status;
        }
        if let Some(conclusion) = payload.conclusion {
            run.conclusion = Some(conclusion);
        }
        if let Some(output) = payload.output
            && let Some(summary) = output.summary
        {
            run.summary = Some(summary);
        }
        json_response(200, &check_run_to_json(run))
    }
}

fn check_run_to_json(run: &SimCheckRun) -> serde_json::Value {
    serde_json::json!({
        "id": run.id,
        "name": run.name,
        "head_sha": run.head_sha,
        "status": run.status,
        "conclusion": run.conclusion,
        "started_at": run.started_at,
        "completed_at": run.completed_at,
        "output": {
            "summary": run.summary,
        },
    })
}

fn default_queued() -> String {
    "queued".to_owned()
}
