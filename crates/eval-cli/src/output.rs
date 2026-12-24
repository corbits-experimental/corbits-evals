//! Terminal and machine-readable output helpers backed by `squelch`.

use std::io::{self, IsTerminal as _, Write as _};
use std::process::ExitCode;

use squelch::style::{
    Align, Badge, Bar, BasicColor, Border, Card, Color, Style, Table, Theme, should_color,
};
use squelch::{Squelch, SquelchArgs, SquelchError};

const BADGE_INK: Color = Color::Adaptive {
    light: BasicColor::Rgb(255, 255, 255),
    dark: BasicColor::Rgb(15, 23, 42),
};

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

/// Writes a single line to stdout, ignoring broken-pipe write errors.
pub(crate) fn write_stdout_line(line: &str) {
    let _ = writeln!(io::stdout(), "{line}");
}

/// Writes a single line to stderr, ignoring write errors.
pub(crate) fn write_stderr_line(line: &str) {
    let _ = writeln!(io::stderr(), "{line}");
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
        let _ = write!(io::stderr(), "{}", err.render_human_styled(stderr_color()));
        return ExitCode::from(err.exit_code);
    }
    Squelch::with_tty(&SquelchArgs::default(), false).emit_error(&err)
}

fn render_badge_with_color(label: &str, bg: Color, color: bool) -> String {
    let rendered = Badge::new(label)
        .fg(BADGE_INK)
        .bg(bg)
        .color_enabled(color)
        .render();
    if color {
        rendered
    } else {
        rendered.trim().to_owned()
    }
}

/// Renders a green semantic PASS badge (plain text when color is disabled).
pub(crate) fn render_badge_pass(label: &str) -> String {
    render_badge_with_color(label, Theme::default().success, stdout_color())
}

/// Renders a red semantic FAIL badge (plain text when color is disabled).
pub(crate) fn render_badge_fail(label: &str) -> String {
    render_badge_with_color(label, Theme::default().error, stdout_color())
}

/// Renders an amber semantic WARN badge (plain text when color is disabled).
pub(crate) fn render_badge_warn(label: &str) -> String {
    render_badge_with_color(label, Theme::default().warn, stdout_color())
}

fn render_bar_with_color(label: &str, value_0_to_1: f64, width: usize, color: bool) -> String {
    let theme = Theme::default();
    let clamped = if value_0_to_1.is_nan() {
        0.0
    } else {
        value_0_to_1.clamp(0.0, 1.0)
    };
    let fill = if clamped >= 0.8 {
        theme.success
    } else if clamped >= 0.5 {
        theme.warn
    } else {
        theme.error
    };
    let bar = Bar::new(clamped, width)
        .fill_fg(fill)
        .track_fg(theme.muted)
        .color_enabled(color)
        .render();
    let pct = clamped * 100.0;
    if label.is_empty() {
        format!("{bar} {pct:5.1}%")
    } else {
        format!("{label} {bar} {pct:5.1}%")
    }
}

/// Renders a visual progress/metric bar with a percentage (`85.0%`).
pub(crate) fn render_bar(label: &str, value_0_to_1: f64, width: usize) -> String {
    render_bar_with_color(label, value_0_to_1, width, stdout_color())
}

fn style_status_cell(cell: String, theme: Theme, color: bool) -> String {
    if !color {
        return cell;
    }
    match cell.as_str() {
        "PASS" => Style::new()
            .fg(theme.success)
            .bold()
            .color_enabled(true)
            .render(&cell),
        "FAIL" => Style::new()
            .fg(theme.error)
            .bold()
            .color_enabled(true)
            .render(&cell),
        "WARN" => Style::new()
            .fg(theme.warn)
            .bold()
            .color_enabled(true)
            .render(&cell),
        _ => cell,
    }
}

/// Formats a regression verdict as a human-readable baseline delta (`+2 fixed, 0 regressions`).
pub(crate) fn format_baseline_delta(
    newly_fixed: usize,
    newly_missed: usize,
    pass_rate_drop: f64,
) -> String {
    let reg_word = if newly_missed == 1 {
        "regression"
    } else {
        "regressions"
    };
    if pass_rate_drop > 0.0 {
        format!(
            "+{newly_fixed} fixed, {newly_missed} {reg_word} ({:.1}% drop)",
            pass_rate_drop * 100.0
        )
    } else {
        format!("+{newly_fixed} fixed, {newly_missed} {reg_word}")
    }
}

/// Renders a key-value summary card with optional trailing body blocks (such as a table).
pub(crate) fn render_card(title: &str, rows: &[(&str, String)], extra_blocks: &[String]) -> String {
    let color = stdout_color();
    let theme = Theme::default();
    let key_style = Style::new().fg(theme.muted).color_enabled(color);
    let mut kv = Table::new(Vec::<String>::new())
        .theme(theme)
        .color_enabled(color);
    for (key, value) in rows {
        kv = kv.row([key_style.render(key), value.clone()]);
    }
    let mut card = Card::new(title)
        .border(Border::Rounded)
        .theme(theme)
        .color_enabled(color);
    if !rows.is_empty() {
        card = card.line(kv.render());
    }
    for block in extra_blocks {
        if !rows.is_empty() {
            card = card.line(String::new());
        }
        card = card.line(block.clone());
    }
    card.render()
}

/// Renders an aligned terminal table using `squelch::style::Table`.
pub(crate) fn render_table<const N: usize>(
    headers: [&str; N],
    rows: Vec<[String; N]>,
    right_align: &[usize],
) -> String {
    let color = stdout_color();
    let theme = Theme::default();
    let mut table = Table::new(headers).theme(theme).color_enabled(color);
    for &col in right_align {
        table = table.align_col(col, Align::Right);
    }
    for row in rows {
        let styled_row = row.map(|cell| style_status_cell(cell, theme, color));
        table = table.row(styled_row);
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

    #[test]
    fn badges_and_bars_render_colored_and_plain() {
        let theme = Theme::default();
        let pass_colored = render_badge_with_color("PASS", theme.success, true);
        assert!(pass_colored.contains("\x1b["));
        assert!(pass_colored.contains("PASS"));

        let pass_plain = render_badge_with_color("PASS", theme.success, false);
        assert!(!pass_plain.contains('\x1b'));
        assert_eq!(pass_plain, "PASS");

        let bar_plain = render_bar_with_color("F1", 0.85, 10, false);
        assert!(!bar_plain.contains('\x1b'));
        assert!(bar_plain.contains("F1"));
        assert!(bar_plain.contains("85.0%"));
        assert!(bar_plain.contains('█'));

        let bar_colored = render_bar_with_color("", 0.25, 8, true);
        assert!(bar_colored.contains("\x1b["));
        assert!(bar_colored.contains("25.0%"));
    }
}
