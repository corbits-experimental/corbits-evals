//! Authentication and REST path dispatch for [`GitHubSim`].

use std::collections::BTreeMap;

use super::{AuthContext, GitHubSim, HttpMethod, SimResponse, error_response, lookup_header};

impl GitHubSim {
    pub(super) fn authenticate(
        &self,
        method: HttpMethod,
        headers: &BTreeMap<String, String>,
    ) -> Result<AuthContext, SimResponse> {
        let is_write = !matches!(method, HttpMethod::Get);
        let auth_header = lookup_header(headers, "authorization");

        let Some(raw_auth) = auth_header else {
            if self.strict_scopes && is_write {
                return Err(error_response(401, "Requires authentication"));
            }
            return Ok(AuthContext {
                principal: "anonymous".to_owned(),
                rate_key: "anonymous".to_owned(),
                scopes: Vec::new(),
                authenticated: false,
            });
        };

        let token = raw_auth
            .strip_prefix("Bearer ")
            .or_else(|| raw_auth.strip_prefix("bearer "))
            .or_else(|| raw_auth.strip_prefix("token "))
            .or_else(|| raw_auth.strip_prefix("Token "))
            .map(str::trim);

        let Some(token_str) = token else {
            return Err(error_response(401, "Bad credentials"));
        };

        let Some(grant) = self.tokens.get(token_str) else {
            return Err(error_response(401, "Bad credentials"));
        };

        if self.strict_scopes && is_write && !grant.scopes.iter().any(|scope| scope == "repo") {
            let mut resp = error_response(403, "Resource not accessible by integration");
            resp.headers
                .insert("X-OAuth-Scopes".to_owned(), grant.scopes.join(", "));
            resp.headers
                .insert("X-Accepted-OAuth-Scopes".to_owned(), "repo".to_owned());
            return Err(resp);
        }

        Ok(AuthContext {
            principal: grant.user.clone(),
            rate_key: token_str.to_owned(),
            scopes: grant.scopes.clone(),
            authenticated: true,
        })
    }

    pub(super) fn route_rest(
        &mut self,
        method: HttpMethod,
        path: &str,
        query: &BTreeMap<String, String>,
        headers: &BTreeMap<String, String>,
        body: Option<&[u8]>,
        auth: &AuthContext,
    ) -> SimResponse {
        let segments: Vec<&str> = path
            .trim_matches('/')
            .split('/')
            .filter(|seg| !seg.is_empty())
            .collect();

        match (method, segments.as_slice()) {
            (HttpMethod::Get, ["search", "issues"]) => self.handle_search_issues(path, query),
            (HttpMethod::Get, ["repos", owner, repo]) => self.handle_get_repo(owner, repo),
            (HttpMethod::Get, ["repos", owner, repo, "issues"]) => {
                self.handle_list_issues(owner, repo, path, query)
            }
            (HttpMethod::Post, ["repos", owner, repo, "issues"]) => {
                self.handle_create_issue(owner, repo, body, auth)
            }
            (HttpMethod::Get, ["repos", owner, repo, "issues", num]) => {
                self.handle_get_issue(owner, repo, num)
            }
            (HttpMethod::Patch, ["repos", owner, repo, "issues", num]) => {
                self.handle_patch_issue(owner, repo, num, body)
            }
            (HttpMethod::Get, ["repos", owner, repo, "issues", num, "comments"]) => {
                self.handle_list_comments(owner, repo, num, false, path, query)
            }
            (HttpMethod::Post, ["repos", owner, repo, "issues", num, "comments"]) => {
                self.handle_create_comment(owner, repo, num, false, body, auth)
            }
            (HttpMethod::Get, ["repos", owner, repo, "pulls"]) => {
                self.handle_list_pulls(owner, repo, path, query)
            }
            (HttpMethod::Post, ["repos", owner, repo, "pulls"]) => {
                self.handle_create_pull(owner, repo, body, auth)
            }
            (HttpMethod::Get, ["repos", owner, repo, "pulls", num]) => {
                self.handle_get_pull(owner, repo, num, headers)
            }
            (HttpMethod::Patch, ["repos", owner, repo, "pulls", num]) => {
                self.handle_patch_pull(owner, repo, num, body)
            }
            (HttpMethod::Get, ["repos", owner, repo, "pulls", num, "files"]) => {
                self.handle_list_pull_files(owner, repo, num, path, query)
            }
            (HttpMethod::Get, ["repos", owner, repo, "pulls", num, "reviews"]) => {
                self.handle_list_reviews(owner, repo, num, path, query)
            }
            (HttpMethod::Post, ["repos", owner, repo, "pulls", num, "reviews"]) => {
                self.handle_create_review(owner, repo, num, body, auth)
            }
            (HttpMethod::Get, ["repos", owner, repo, "pulls", num, "comments"]) => {
                self.handle_list_comments(owner, repo, num, true, path, query)
            }
            (HttpMethod::Post, ["repos", owner, repo, "pulls", num, "comments"]) => {
                self.handle_create_comment(owner, repo, num, true, body, auth)
            }
            (HttpMethod::Get, ["repos", owner, repo, "commits", git_ref, "check-runs"]) => {
                self.handle_list_check_runs(owner, repo, git_ref)
            }
            (HttpMethod::Post, ["repos", owner, repo, "check-runs"]) => {
                self.handle_create_check_run(owner, repo, body)
            }
            (HttpMethod::Get, ["repos", owner, repo, "check-runs", id]) => {
                self.handle_get_check_run(owner, repo, id)
            }
            (HttpMethod::Patch, ["repos", owner, repo, "check-runs", id]) => {
                self.handle_patch_check_run(owner, repo, id, body)
            }
            _ => error_response(404, "Not Found"),
        }
    }
}
