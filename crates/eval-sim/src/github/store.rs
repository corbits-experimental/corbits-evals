//! Repository seeding and metadata handlers for [`GitHubSim`].

use std::collections::BTreeMap;

use crate::config::{
    CheckRunSeed, CommentSeed, IssueSeed, PullFileSeed, PullSeed, RepoSeed, ReviewSeed,
    resolve_repo_coords,
};

use super::pulls::normalize_review_event;
use super::{
    GitHubSim, SimCheckRun, SimComment, SimError, SimIssue, SimPull, SimPullFile, SimRepo,
    SimResponse, SimReview, SimUser, error_response, json_response, repo_key, synthetic_sha,
};

impl GitHubSim {
    pub(super) fn handle_get_repo(&self, owner: &str, name: &str) -> SimResponse {
        let Some(repo) = self.repos.get(&repo_key(owner, name)) else {
            return error_response(404, "Not Found");
        };
        json_response(200, &repo_to_json(repo, &self.base_url))
    }

    pub(super) fn seed_from_initial(&mut self) -> Result<(), SimError> {
        let seed = self.initial_config.seed.clone();
        for user in seed.users {
            let id = user.id.unwrap_or_else(|| self.alloc_id());
            self.users.insert(
                user.login.clone(),
                SimUser {
                    id,
                    login: user.login,
                    name: user.name,
                    email: user.email,
                },
            );
        }
        for repo_seed in seed.repositories {
            self.seed_repo(repo_seed)?;
        }
        for issue_seed in seed.issues {
            self.seed_issue(issue_seed)?;
        }
        for pull_seed in seed.pulls {
            self.seed_pull(pull_seed)?;
        }
        for file_seed in seed.files {
            self.seed_top_level_pull_file(file_seed)?;
        }
        for comment_seed in seed.comments {
            self.seed_comment(comment_seed, None, false)?;
        }
        for review_seed in seed.reviews {
            self.seed_review(review_seed, None)?;
        }
        for check_seed in seed.check_runs {
            self.seed_check_run(check_seed)?;
        }
        Ok(())
    }

    fn seed_repo(&mut self, seed: RepoSeed) -> Result<(), SimError> {
        let (owner, name) = resolve_repo_coords(
            seed.full_name.as_deref(),
            seed.owner.as_deref(),
            seed.name.as_deref(),
        )?;
        let id = self.alloc_id();
        let mut branches = seed.branches;
        if !branches.contains_key(&seed.default_branch) {
            branches.insert(
                seed.default_branch.clone(),
                synthetic_sha(&format!("{owner}/{name}:{}", seed.default_branch)),
            );
        }
        let full_name = format!("{owner}/{name}");
        self.repos.insert(
            repo_key(&owner, &name),
            SimRepo {
                id,
                owner,
                name,
                full_name,
                description: seed.description,
                private: seed.private,
                default_branch: seed.default_branch,
                branches,
                files: seed.files,
                next_number: 1,
                issues: BTreeMap::new(),
                pulls: BTreeMap::new(),
                comments: Vec::new(),
                reviews: Vec::new(),
                check_runs: BTreeMap::new(),
            },
        );
        Ok(())
    }

    fn ensure_repo(&mut self, owner: &str, name: &str) -> String {
        let key = repo_key(owner, name);
        if !self.repos.contains_key(&key) {
            let id = self.alloc_id();
            let mut branches = BTreeMap::new();
            branches.insert(
                "main".to_owned(),
                synthetic_sha(&format!("{owner}/{name}:main")),
            );
            self.repos.insert(
                key.clone(),
                SimRepo {
                    id,
                    owner: owner.to_owned(),
                    name: name.to_owned(),
                    full_name: format!("{owner}/{name}"),
                    description: None,
                    private: false,
                    default_branch: "main".to_owned(),
                    branches,
                    files: BTreeMap::new(),
                    next_number: 1,
                    issues: BTreeMap::new(),
                    pulls: BTreeMap::new(),
                    comments: Vec::new(),
                    reviews: Vec::new(),
                    check_runs: BTreeMap::new(),
                },
            );
        }
        key
    }

    fn seed_issue(&mut self, seed: IssueSeed) -> Result<(), SimError> {
        let (owner, name) = resolve_repo_coords(
            seed.repo.as_deref(),
            seed.owner.as_deref(),
            seed.name.as_deref(),
        )?;
        let key = self.ensure_repo(&owner, &name);
        let id = self.alloc_id();
        let created_at = seed.created_at.unwrap_or_else(|| self.tick_iso());
        let updated_at = seed.updated_at.unwrap_or_else(|| created_at.clone());
        let Some(repo) = self.repos.get_mut(&key) else {
            return Ok(());
        };
        let number = seed.number.unwrap_or(repo.next_number);
        repo.next_number = repo.next_number.max(number.saturating_add(1));
        repo.issues.insert(
            number,
            SimIssue {
                id,
                number,
                title: seed.title,
                body: seed.body,
                state: seed.state,
                user: seed.user.unwrap_or_else(|| "admin".to_owned()),
                labels: seed.labels,
                assignees: seed.assignees,
                created_at,
                updated_at,
                closed_at: seed.closed_at,
            },
        );
        Ok(())
    }

    fn seed_pull(&mut self, seed: PullSeed) -> Result<(), SimError> {
        let (owner, name) = resolve_repo_coords(
            seed.repo.as_deref(),
            seed.owner.as_deref(),
            seed.name.as_deref(),
        )?;
        let key = self.ensure_repo(&owner, &name);
        let id = self.alloc_id();
        let created_at = seed.created_at.unwrap_or_else(|| self.tick_iso());
        let updated_at = seed.updated_at.unwrap_or_else(|| created_at.clone());

        let number = {
            let Some(repo) = self.repos.get_mut(&key) else {
                return Ok(());
            };
            let num = seed.number.unwrap_or(repo.next_number);
            repo.next_number = repo.next_number.max(num.saturating_add(1));
            let head_sha = seed
                .head_sha
                .unwrap_or_else(|| synthetic_sha(&format!("{key}:pr:{num}:head")));
            let base_sha = seed
                .base_sha
                .or_else(|| repo.branches.get(&seed.base).cloned())
                .unwrap_or_else(|| synthetic_sha(&format!("{key}:pr:{num}:base")));
            let files = seed.files.into_iter().map(convert_pull_file).collect();
            repo.pulls.insert(
                num,
                SimPull {
                    id,
                    number: num,
                    title: seed.title,
                    body: seed.body,
                    state: seed.state,
                    draft: seed.draft,
                    user: seed.user.unwrap_or_else(|| "admin".to_owned()),
                    head_ref: seed.head,
                    head_sha,
                    base_ref: seed.base,
                    base_sha,
                    labels: seed.labels,
                    files,
                    created_at,
                    updated_at,
                    closed_at: seed.closed_at,
                    merged_at: seed.merged_at,
                },
            );
            num
        };

        for comment in seed.comments {
            self.seed_comment(comment, Some((&owner, &name, number)), true)?;
        }
        for review in seed.reviews {
            self.seed_review(review, Some((&owner, &name, number)))?;
        }
        Ok(())
    }

    fn seed_top_level_pull_file(&mut self, seed: PullFileSeed) -> Result<(), SimError> {
        let (owner, name) = resolve_repo_coords(
            seed.repo.as_deref(),
            seed.owner.as_deref(),
            seed.name.as_deref(),
        )?;
        let Some(pull_number) = seed.pull_number else {
            return Ok(());
        };
        let key = repo_key(&owner, &name);
        if let Some(repo) = self.repos.get_mut(&key)
            && let Some(pull) = repo.pulls.get_mut(&pull_number)
        {
            pull.files.push(convert_pull_file(seed));
        }
        Ok(())
    }

    fn seed_comment(
        &mut self,
        seed: CommentSeed,
        default_target: Option<(&str, &str, u64)>,
        default_is_review: bool,
    ) -> Result<(), SimError> {
        let (owner, name, number) = match default_target {
            Some((o, n, num)) if seed.repo.is_none() && seed.owner.is_none() => {
                (o.to_owned(), n.to_owned(), seed.issue_number.unwrap_or(num))
            }
            _ => {
                let (o, n) = resolve_repo_coords(
                    seed.repo.as_deref(),
                    seed.owner.as_deref(),
                    seed.name.as_deref(),
                )?;
                (o, n, seed.issue_number.unwrap_or(1))
            }
        };
        let key = self.ensure_repo(&owner, &name);
        let id = self.alloc_id();
        let created_at = seed.created_at.unwrap_or_else(|| self.tick_iso());
        let updated_at = seed.updated_at.unwrap_or_else(|| created_at.clone());
        if let Some(repo) = self.repos.get_mut(&key) {
            let is_review = default_is_review || seed.path.is_some();
            repo.comments.push(SimComment {
                id,
                issue_number: number,
                is_pull_review_comment: is_review,
                user: seed.user.unwrap_or_else(|| "user1".to_owned()),
                body: seed.body,
                path: seed.path,
                line: seed.line,
                commit_id: seed.commit_id,
                created_at,
                updated_at,
            });
        }
        Ok(())
    }

    fn seed_review(
        &mut self,
        seed: ReviewSeed,
        default_target: Option<(&str, &str, u64)>,
    ) -> Result<(), SimError> {
        let (owner, name, number) = match default_target {
            Some((o, n, num)) if seed.repo.is_none() && seed.owner.is_none() => {
                (o.to_owned(), n.to_owned(), seed.pull_number.unwrap_or(num))
            }
            _ => {
                let (o, n) = resolve_repo_coords(
                    seed.repo.as_deref(),
                    seed.owner.as_deref(),
                    seed.name.as_deref(),
                )?;
                (o, n, seed.pull_number.unwrap_or(1))
            }
        };
        let key = self.ensure_repo(&owner, &name);
        let id = self.alloc_id();
        let submitted_at = seed.submitted_at.unwrap_or_else(|| self.tick_iso());
        if let Some(repo) = self.repos.get_mut(&key) {
            let commit_id = seed.commit_id.unwrap_or_else(|| {
                repo.pulls
                    .get(&number)
                    .map_or_else(|| synthetic_sha("review"), |p| p.head_sha.clone())
            });
            repo.reviews.push(SimReview {
                id,
                pull_number: number,
                user: seed.user.unwrap_or_else(|| "user1".to_owned()),
                body: seed.body,
                state: normalize_review_event(&seed.state),
                commit_id,
                submitted_at,
            });
        }
        Ok(())
    }

    fn seed_check_run(&mut self, seed: CheckRunSeed) -> Result<(), SimError> {
        let (owner, name) = resolve_repo_coords(
            seed.repo.as_deref(),
            seed.owner.as_deref(),
            seed.name.as_deref(),
        )?;
        let key = self.ensure_repo(&owner, &name);
        let id = self.alloc_id();
        let started_at = self.tick_iso();
        let completed_at = if seed.status == "completed" {
            Some(started_at.clone())
        } else {
            None
        };
        if let Some(repo) = self.repos.get_mut(&key) {
            repo.check_runs.insert(
                id,
                SimCheckRun {
                    id,
                    name: seed.check_name,
                    head_sha: seed.head_sha,
                    status: seed.status,
                    conclusion: seed.conclusion,
                    summary: seed.summary,
                    started_at,
                    completed_at,
                },
            );
        }
        Ok(())
    }
}

pub(super) fn convert_pull_file(seed: PullFileSeed) -> SimPullFile {
    let changes = seed
        .changes
        .unwrap_or_else(|| seed.additions.saturating_add(seed.deletions));
    let sha = seed
        .sha
        .unwrap_or_else(|| synthetic_sha(&format!("{}:{}", seed.filename, seed.patch)));
    SimPullFile {
        sha,
        filename: seed.filename,
        status: seed.status,
        additions: seed.additions,
        deletions: seed.deletions,
        changes,
        patch: seed.patch,
        previous_filename: seed.previous_filename,
    }
}

fn repo_to_json(repo: &SimRepo, base_url: &str) -> serde_json::Value {
    serde_json::json!({
        "id": repo.id,
        "name": repo.name,
        "full_name": repo.full_name,
        "private": repo.private,
        "owner": { "login": repo.owner },
        "description": repo.description,
        "default_branch": repo.default_branch,
        "url": format!("{base_url}/repos/{}", repo.full_name),
    })
}
