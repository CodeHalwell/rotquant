//! Read-only study browser. Plot measured, comparable exports from the study itself.
use eframe::egui::{
    self, Align2, Color32, FontId, Rect, RichText, Sense, StrokeKind, Ui, pos2, vec2,
};
use serde_json::Value;

const CARD: Color32 = Color32::from_rgb(25, 27, 29);
const BORDER: Color32 = Color32::from_rgb(48, 50, 54);
const MUTED: Color32 = Color32::from_rgb(166, 168, 173);
const INK: Color32 = Color32::from_rgb(245, 245, 246);
const GOOD: Color32 = Color32::from_rgb(100, 216, 164);
const ERROR: Color32 = Color32::from_rgb(251, 145, 133);

fn rows(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn unit(bytes: u64) -> (f64, &'static str) {
    match bytes {
        0..1_000 => (1., "B"),
        1_000..1_000_000 => (1e3, "kB"),
        1_000_000..1_000_000_000 => (1e6, "MB"),
        1_000_000_000..1_000_000_000_000 => (1e9, "GB"),
        _ => (1e12, "TB"),
    }
}

pub(crate) fn size(bytes: u64) -> String {
    let (scale, suffix) = unit(bytes);
    let digits = if scale == 1. { 0 } else { 3 };
    format!("{:.*} {suffix}", digits, bytes as f64 / scale)
}

fn delta(t: &Value) -> Option<f64> {
    t["increase"]
        .as_f64()
        .map(|x| x * 100.)
        .filter(|x| x.is_finite())
}

fn step_label(t: &Value) -> String {
    let id = t["number"]
        .as_u64()
        .map_or_else(|| "—".into(), |n| format!("{n:03}"));
    format!("{}   {id}", t["tier"].as_str().unwrap_or("—"))
}

fn coding(metrics: &Value) -> Option<(String, Color32)> {
    if metrics.is_null() {
        return None;
    }
    let (label, color) = match metrics["passed"].as_bool() {
        Some(true) => ("Pass", GOOD),
        Some(false) => ("Failed", ERROR),
        None => ("Unscored", MUTED),
    };
    let percent = |key: &str| {
        metrics[key]
            .as_f64()
            .filter(|n| (0.0..=1.0).contains(n))
            .map_or_else(|| "—".to_owned(), |n| format!("{:.0}%", n * 100.))
    };
    let examples = metrics["examples"]
        .as_u64()
        .map_or_else(|| "—".to_owned(), |n| n.to_string());
    let mut details = String::new();
    for (key, reason) in [
        ("new_capped_copies", "new copies at the token limit"),
        ("invalid_answers", "invalid answers"),
    ] {
        if let Some(values) = metrics[key].as_array()
            && !values.is_empty()
        {
            details.push_str(&format!("  ·  {} {reason}", values.len()));
        }
    }
    Some((
        format!(
            "Loop check  ·  {label}  ·  {examples} prompts  ·  {} loops  ·  {} reference  ·  {} completed{details}",
            percent("repetition_rate"),
            percent("reference_repetition_rate"),
            percent("completion_rate")
        ),
        color,
    ))
}

fn detail(t: &Value) -> String {
    let mut text = step_label(t);
    if let Some(bytes) = t["bytes"].as_u64() {
        text.push_str(&format!("\n{bytes} bytes"));
    }
    if let Some(change) = delta(t) {
        text.push_str(&format!("\nSelection PPL {change:+.4}%"));
    }
    if let Some(tokens) = t["tokens"].as_u64() {
        text.push_str(&format!("  ·  {tokens} targets"));
    }
    if let Some((summary, _)) = coding(&t["repetition"]) {
        text.push_str(&format!("\n{summary}"));
    }
    if let Some(widths) = t["widths"].as_object() {
        for (bits, count) in widths {
            text.push_str(&format!("\n{bits} bit  ×  {count}"));
        }
    }
    if let Some(reason) = t["advice"]["reason"].as_str() {
        text.push_str(&format!("\n{reason}"));
    }
    text
}

fn status(ui: &mut Ui, value: &Value, accent: Color32) {
    let status = value["status"].as_str().unwrap_or("unknown");
    let color = match status {
        "passed" if value["qualified"] == true => GOOD,
        "failed" | "no_qualified_model" | "incomplete" | "budget_exhausted" => ERROR,
        _ => accent,
    };
    let mut label = status.replace('_', " ");
    if let Some(first) = label.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    if let Some(tier) = value["tier"].as_str() {
        label = format!("{tier}  ·  {label}");
    }
    egui::Frame::new()
        .fill(color.gamma_multiply(0.10))
        .corner_radius(6)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(label).color(color).strong().size(12.));
        });
}

struct Trial<'a> {
    row: &'a Value,
    frontier: bool,
    finalist: bool,
}

struct Axis {
    min: f64,
    span: f64,
    ticks: usize,
    decimals: usize,
}

impl Axis {
    fn new(values: impl Iterator<Item = f64>, target: f64, min_step: f64) -> Self {
        let (mut low, mut high) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        // Give a single measured candidate room without implying extra observations.
        if high == low {
            let pad = (high.abs() * 0.02).max(min_step);
            low -= pad;
            high += pad;
        }
        let raw = ((high - low) / target).max(min_step);
        let power = 10f64.powf(raw.log10().floor());
        let step = [1., 2., 5., 10.]
            .into_iter()
            .map(|k| k * power)
            .find(|&v| v >= raw)
            .unwrap_or(raw);
        let min = (low / step).floor() * step;
        let ticks = ((high - min) / step).ceil().clamp(1., 10.) as usize;
        Self {
            min,
            span: ticks as f64 * step,
            ticks,
            decimals: (-step.log10().floor()).clamp(0., 12.) as usize,
        }
    }

    fn fraction(&self, value: f64) -> f32 {
        ((value - self.min) / self.span) as f32
    }

    fn tick(&self, i: usize) -> (f32, String) {
        let k = i as f64 / self.ticks as f64;
        let value = self.min + self.span * k;
        let label = if value.abs() < self.span * 1e-10 {
            "0".into()
        } else {
            format!("{:.*}", self.decimals, value)
        };
        (k as f32, label)
    }
}

fn chart(ui: &mut Ui, trials: &[Trial<'_>], accent: Color32) {
    let mut measured: Vec<_> = trials
        .iter()
        .filter_map(|trial| {
            let t = trial.row;
            let bytes = t["bytes"].as_u64()?;
            let change = delta(t)?;
            (t["status"] == "development_only" && bytes > 0).then_some((bytes, change, trial))
        })
        .collect();
    measured.sort_by_key(|p| p.0);
    let Some(&(max_bytes, _, _)) = measured.last() else {
        ui.label(RichText::new("No measured exports with selection PPL.").color(MUTED));
        return;
    };

    let width = ui.available_width();
    if width < 220. {
        return;
    }
    let (response, paint) = ui.allocate_painter(vec2(width, 248.), Sense::hover());
    let frame = response.rect;
    paint.rect(frame, 10., CARD, (1., BORDER), StrokeKind::Inside);
    let (scale, suffix) = unit(max_bytes);
    let x = Axis::new(
        measured.iter().map(|p| p.0 as f64 / scale),
        ((width - 100.) / 90.).clamp(2., 7.) as f64,
        1. / scale,
    );
    let y = Axis::new(measured.iter().map(|p| p.1), 6., 1e-5);
    let grid = Rect::from_min_max(frame.min + vec2(62., 48.), frame.max - vec2(38., 48.));
    let font = FontId::proportional(11.5);
    let left = frame.left() + 16.;
    let top = frame.top() + 21.;
    let bold = egui::FontFamily::Name("bold".into());
    let heading = if ui.fonts(|f| f.families().contains(&bold)) {
        FontId::new(14., bold)
    } else {
        FontId::proportional(14.)
    };
    paint.text(
        pos2(left, top),
        Align2::LEFT_CENTER,
        "Selection PPL change (%)",
        heading,
        INK,
    );
    if width > 330. {
        let dot = pos2(frame.right() - 116., top);
        paint.line_segment([dot - vec2(12., 0.), dot + vec2(12., 0.)], (1.5, accent));
        paint.circle_filled(dot, 3.5, accent);
        paint.text(
            dot + vec2(20., 0.),
            Align2::LEFT_CENTER,
            "Pareto frontier",
            FontId::proportional(12.),
            MUTED,
        );
    }
    paint.text(
        pos2(grid.center().x, frame.bottom() - 13.),
        Align2::CENTER_CENTER,
        format!("Export size ({suffix})"),
        font.clone(),
        MUTED,
    );
    for i in 0..=y.ticks {
        let (frac, label) = y.tick(i);
        let h = grid.bottom() - grid.height() * frac;
        let color = if label == "0" {
            Color32::from_gray(88)
        } else {
            BORDER
        };
        paint.line_segment([pos2(grid.left(), h), pos2(grid.right(), h)], (1., color));
        paint.text(
            pos2(grid.left() - 12., h),
            Align2::RIGHT_CENTER,
            label,
            font.clone(),
            MUTED,
        );
    }
    for i in 0..=x.ticks {
        let (frac, label) = x.tick(i);
        let w = grid.left() + grid.width() * frac;
        paint.line_segment(
            [pos2(w, grid.top()), pos2(w, grid.bottom())],
            (0.75, BORDER),
        );
        paint.text(
            pos2(w, grid.bottom() + 13.),
            Align2::CENTER_CENTER,
            label,
            font.clone(),
            MUTED,
        );
    }
    let points: Vec<_> = measured
        .iter()
        .map(|&(bytes, change, trial)| {
            (
                pos2(
                    grid.left() + x.fraction(bytes as f64 / scale) * grid.width(),
                    grid.bottom() - y.fraction(change) * grid.height(),
                ),
                trial,
            )
        })
        .collect();
    for &(point, trial) in &points {
        if !trial.frontier {
            paint.circle_filled(point, 3.5, MUTED);
        }
    }
    let line: Vec<_> = points
        .iter()
        .filter(|p| p.1.frontier)
        .map(|p| p.0)
        .collect();
    if line.len() >= 2 {
        paint.line(line, (2., accent));
    }
    // Label only well-spaced points. Coincident trials share a hover card.
    let mut last_label = f32::NEG_INFINITY;
    for &(point, trial) in points.iter().filter(|p| p.1.frontier) {
        paint.circle_filled(point, 7., accent.gamma_multiply(0.14));
        paint.circle(point, 4., accent, (1., CARD));
        let label = point - vec2(0., 17.);
        if let Some(tier) = trial.row["tier"].as_str()
            && point.x - last_label > 46.
            && label.y > grid.top()
            && !points.iter().any(|p| p.0.distance(label) < 15.)
        {
            paint.text(label, Align2::CENTER_CENTER, tier, font.clone(), INK);
            last_label = point.x;
        }
    }
    if let Some(mouse) = response.hover_pos() {
        let nearest = points
            .iter()
            .map(|p| p.0)
            .min_by(|a, b| a.distance_sq(mouse).total_cmp(&b.distance_sq(mouse)));
        if let Some(focus) = nearest.filter(|p| p.distance(mouse) < 13.) {
            paint.circle_stroke(focus, 8., (1.5, INK));
            response.on_hover_ui_at_pointer(|ui| {
                for &(_, trial) in points.iter().filter(|p| p.0.distance(focus) < 1.) {
                    ui.label(detail(trial.row));
                }
            });
        }
    }
}

fn table(ui: &mut Ui, trials: &[Trial<'_>], accent: Color32) {
    egui::ScrollArea::horizontal()
        .id_salt("study-trials")
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.;
            let width = ui.available_width().max(540.);
            let columns = [12., width * 0.24, width * 0.51, width * 0.69, width * 0.75];
            let align = [
                Align2::LEFT_CENTER,
                Align2::LEFT_CENTER,
                Align2::RIGHT_CENTER,
                Align2::RIGHT_CENTER,
                Align2::LEFT_CENTER,
            ];
            for i in 0..=trials.len() {
                let check = i
                    .checked_sub(1)
                    .and_then(|j| coding(&trials[j].row["repetition"]));
                let height = if check.is_some() { 54. } else { 36. };
                let (response, paint) = ui.allocate_painter(vec2(width, height), Sense::hover());
                let rect = response.rect;
                let label_y = rect.top() + 18.;
                let mut color = INK;
                let labels = if i == 0 {
                    color = MUTED;
                    ["Trial", "Bits", "Export", "PPL change", "Selection"].map(String::from)
                } else {
                    let trial = &trials[i - 1];
                    let t = trial.row;
                    if response.hovered() {
                        paint.rect_filled(rect, 6., CARD);
                    }
                    response.on_hover_text_at_pointer(detail(t));
                    let bits = t["widths"]
                        .as_object()
                        .filter(|o| !o.is_empty())
                        .map(|o| {
                            let keys = o.keys().cloned().collect::<Vec<_>>().join(" / ");
                            if keys.len() > 11 {
                                "Mixed".into()
                            } else {
                                keys
                            }
                        })
                        .unwrap_or_else(|| "—".into());
                    let result = if t["status"] != "development_only" {
                        t["status"].as_str().unwrap_or("unknown").replace('_', " ")
                    } else if t["within_budget"] == false {
                        "Over budget".into()
                    } else if trial.finalist {
                        "Finalist".into()
                    } else {
                        "Development".into()
                    };
                    if trial.frontier {
                        paint.rect_filled(
                            Rect::from_min_size(pos2(rect.left(), label_y - 7.), vec2(3., 14.)),
                            2.,
                            accent,
                        );
                        color = accent;
                    }
                    [
                        step_label(t),
                        bits,
                        t["bytes"].as_u64().map_or_else(|| "—".into(), size),
                        delta(t).map_or_else(|| "—".into(), |v| format!("{v:+.3}%")),
                        result,
                    ]
                };
                for (j, label) in labels.iter().enumerate() {
                    let tint = if i == 0 || j == 0 {
                        color
                    } else if j == 4 {
                        MUTED
                    } else {
                        INK
                    };
                    paint.text(
                        pos2(rect.left() + columns[j], label_y),
                        align[j],
                        label,
                        FontId::proportional(if i == 0 { 12.5 } else { 13.5 }),
                        tint,
                    );
                }
                if let Some((summary, color)) = check {
                    paint.text(
                        pos2(rect.left() + columns[0], rect.top() + 38.),
                        Align2::LEFT_CENTER,
                        summary,
                        FontId::proportional(12.5),
                        color,
                    );
                }
                paint.line_segment([rect.left_bottom(), rect.right_bottom()], (1., BORDER));
            }
        });
}

pub fn show(ui: &mut Ui, report: &Value, accent: Color32) {
    if report["format"] != "rotquant-study-v1" {
        // Direct optimiser reports nest development measurements in each
        // candidate. The top-level repetition block can include reloads.
        for (i, trial) in rows(&report["trials"]).iter().enumerate() {
            if let Some((summary, color)) = coding(&trial["selection"]["repetition"]) {
                ui.colored_label(color, format!("Trial {}  ·  {summary}", i + 1));
            }
        }
        let json = serde_json::to_string_pretty(report).unwrap_or_else(|_| report.to_string());
        egui::ScrollArea::horizontal()
            .id_salt("plan-json")
            .show(ui, |ui| {
                ui.add(
                    egui::Label::new(RichText::new(json).monospace().size(12.).color(MUTED))
                        .extend()
                        .selectable(true),
                );
            });
        return;
    }
    let frontier = rows(&report["frontier"]);
    let finalists = rows(&report["finalists"]);
    let trials: Vec<_> = rows(&report["trials"])
        .iter()
        .map(|row| Trial {
            row,
            frontier: frontier.contains(&row["number"]),
            finalist: finalists.contains(&row["number"]),
        })
        .collect();
    if let Some(model) = report["model"].as_str() {
        ui.add(
            egui::Label::new(RichText::new(model).monospace().size(12.).color(MUTED)).truncate(),
        );
    }
    ui.horizontal_wrapped(|ui| {
        status(ui, report, accent);
        ui.label(
            RichText::new(format!(
                "{} trials  ·  {} on frontier  ·  {} finalists",
                trials.len(),
                frontier.len(),
                finalists.len()
            ))
            .color(MUTED)
            .size(13.),
        );
        if let Some(seconds) = report["seconds"].as_f64() {
            ui.label(
                RichText::new(format!("·  {seconds:.1} s"))
                    .color(MUTED)
                    .size(13.),
            );
        }
    });
    for key in ["reason", "error"] {
        if let Some(message) = report[key].as_str() {
            ui.label(RichText::new(message).color(ERROR));
        }
    }
    let confirmations = rows(&report["confirmations"]);
    if !confirmations.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Confirmation").color(MUTED));
            for item in confirmations {
                status(ui, item, accent);
            }
        });
    }
    ui.add_space(6.);
    chart(ui, &trials, accent);
    if !trials.is_empty() {
        ui.add_space(6.);
        table(ui, &trials, accent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn coding_detail_pairs_rates_without_treating_missing_as_zero() {
        let trial = json!({"number":1,"tier":"RQ3","repetition":{
            "passed":false, "examples":3, "repetition_rate":1./3.,
            "reference_repetition_rate":0., "completion_rate":2./3.
        }});
        let rendered = detail(&trial);
        for label in [
            "Failed",
            "3 prompts",
            "33% loops",
            "0% reference",
            "67% completed",
        ] {
            assert!(rendered.contains(label), "{rendered}");
        }
        assert_eq!(coding(&trial["repetition"]).unwrap().1, ERROR);
        assert!(!detail(&json!({"tier":"RQ3"})).contains("Loop check"));
        let (pending, color) = coding(&json!({"passed":null})).unwrap();
        assert_eq!(color, MUTED);
        assert!(pending.contains("Unscored") && !pending.contains("0%"));
    }
}
