//! `/_emulate/*` control-plane handlers for [`GitHubSim`].

use super::{GitHubSim, HttpMethod, SimResponse, SimSnapshot, error_response, json_response};

impl GitHubSim {
    pub(super) fn handle_control_plane(
        &mut self,
        method: HttpMethod,
        path: &str,
        body: Option<&[u8]>,
    ) -> SimResponse {
        match (method, path) {
            (HttpMethod::Get, "/_emulate/health") => json_response(
                200,
                &serde_json::json!({
                    "status": "ok",
                    "service": "github",
                    "cutoff": self.cutoff_iso,
                    "repos": self.repos.len(),
                }),
            ),
            (HttpMethod::Post, "/_emulate/reset") => match self.reset() {
                Ok(()) => json_response(
                    200,
                    &serde_json::json!({
                        "status": "reset",
                        "state_hash": self.state_hash(),
                    }),
                ),
                Err(err) => error_response(500, &err.to_string()),
            },
            (HttpMethod::Get, "/_emulate/snapshot") => json_response(200, &self.snapshot()),
            (HttpMethod::Post, "/_emulate/restore") => {
                let Some(raw) = body else {
                    return error_response(400, "missing snapshot body");
                };
                match serde_json::from_slice::<SimSnapshot>(raw) {
                    Ok(snapshot) => {
                        self.restore(snapshot);
                        json_response(
                            200,
                            &serde_json::json!({
                                "status": "restored",
                                "state_hash": self.state_hash(),
                            }),
                        )
                    }
                    Err(err) => error_response(400, &format!("invalid snapshot JSON: {err}")),
                }
            }
            _ => error_response(404, "Not Found"),
        }
    }
}
