//! Terminal and machine-readable output helpers backed by `squelch`.

use std::io::{self, IsTerminal as _};
use std::process::ExitCode;

use squelch::style::{Align, Card, Table, Theme, should_color};
use squelch::{Squelch, SquelchArgs, SquelchError};

fn classify_error(message: &str) -> SquelchError {
    let lower = message.to_ascii_lowercase();
    if lower.contains("does not exist") || lower.contains("not found") {
        return SquelchError::not_found(message);
    }
    if lower.contains("must be")
        || lower.contains("only valid with")
        || lower.contains("unknown ")
        || lower.contains("invalid")
    {
        return SquelchError::invalid_input(message).with_exit_code(1);
    }
    SquelchError::new("COMMAND_ERROR", message)
}

fn stdout_color() -> bool {
    io::stdout().is_terminal() && should_color(None)
}

fn stderr_color() -> bool {
    io::stderr().is_terminal() && should_color(None)
}

/// Renders a CLI error to stderr using `squelch`: JSON when `--json` is active,
/// a styled `squelch` card on interactive TTYs, or compact TOON when piped.
pub(crate) fn emit_error(message: &str, json: bool) -> ExitCode {
    let err = classify_error(message);
    if json {
        let args = SquelchArgs {
            json: true,
            ..SquelchArgs::default()
        };
        return Squelch::with_tty(&args, false).emit_error(&err);
    }
    if io::stderr().is_terminal() {
        eprint!("{}", err.render_human_styled(stderr_color()));
        return ExitCode::from(err.exit_code);
    }
    Squelch::with_tty(&SquelchArgs::default(), false).emit_error(&err)
}

/// Renders a key-value summary card with optional trailing body blocks (such as a table).
pub(crate) fn render_card(title: &str, rows: &[(&str, String)], extra_blocks: &[String]) -> String {
    let color = stdout_color();
    let theme = Theme::default();
    let mut kv = Table::new(Vec::<String>::new())
        .theme(theme)
        .color_enabled(color);
    for (key, value) in rows {
        kv = kv.row([(*key).to_owned(), value.clone()]);
    }
    let mut card = Card::new(title)
        .theme(theme)
        .color_enabled(color)
        .line(kv.render());
    for block in extra_blocks {
        card = card.line(String::new()).line(block.clone());
    }
    card.render()
}

/// Renders an aligned terminal table using `squelch::style::Table`.
pub(crate) fn render_table<const N: usize>(
    headers: [&str; N],
    rows: Vec<[String; N]>,
    right_align: &[usize],
) -> String {
    let mut table = Table::new(headers)
        .theme(Theme::default())
        .color_enabled(stdout_color());
    for &col in right_align {
        table = table.align_col(col, Align::Right);
    }
    for row in rows {
        table = table.row(row);
    }
    table.render()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_rendering_supports_json_toon_and_styled_cards() {
        let err = classify_error("score target does not exist: missing.json");
        assert_eq!(err.code, "NOT_FOUND");
        assert_eq!(err.exit_code, 1);

        let json_args = SquelchArgs {
            json: true,
            ..SquelchArgs::default()
        };
        let json_out = Squelch::with_tty(&json_args, false).render_error(&err);
        let parsed: serde_json::Value = serde_json::from_str(&json_out).unwrap_or_default();
        assert_eq!(
            parsed.get("code").and_then(|v| v.as_str()),
            Some("NOT_FOUND")
        );
        assert!(json_out.contains("missing.json"));

        let toon_out = Squelch::with_tty(&SquelchArgs::default(), false).render_error(&err);
        assert!(toon_out.contains("code: NOT_FOUND"));
        assert!(toon_out.contains("missing.json"));

        let styled = err.render_human_styled(false);
        assert!(styled.contains("ERROR"));
        assert!(styled.contains("missing.json"));
    }

    #[test]
    fn card_and_table_render_cleanly() {
        let tbl = render_table(
            ["Metric", "Value"],
            vec![["Precision".to_owned(), "0.9500".to_owned()]],
            &[1],
        );
        let card = render_card("Score Summary", &[("Run", "r1".to_owned())], &[tbl]);
        assert!(card.contains("Score Summary"));
        assert!(card.contains("Precision"));
        assert!(card.contains("0.9500"));
    }
}
