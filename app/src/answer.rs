//! A display-only Markdown subset for streamed replies. Links and HTML stay text.
use crate::style::{BORDER, MUTED, WHITE};
use eframe::egui::{
    Align, Color32, FontFamily, FontId, Frame, Label, Layout, RichText, Stroke, TextFormat, Ui,
    text::LayoutJob,
};

#[derive(Debug, PartialEq)]
enum Block<'a> {
    Paragraph(&'a str),
    Heading(usize, &'a str),
    Item(usize, &'a str, &'a str),
    Code(&'a str, &'a str),
}

fn line(text: &str) -> (&str, &str) {
    let (line, rest) = text.split_once('\n').unwrap_or((text, ""));
    (line.trim_end_matches('\r'), rest)
}

fn marker(line: &str) -> Option<Block<'_>> {
    let trimmed = line.trim_start();
    let indent = (line.len() - trimmed.len()).min(12);
    let (tag, body) = trimmed.split_once([' ', '\t'])?;
    let body = body.trim_start();
    if (1..=6).contains(&tag.len()) && tag.bytes().all(|c| c == b'#') {
        Some(Block::Heading(tag.len(), body))
    } else if matches!(tag, "-" | "*" | "+" | "•") {
        Some(Block::Item(indent, "•", body))
    } else {
        let n = tag.strip_suffix(['.', ')'])?;
        ((1..=9).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit()))
            .then_some(Block::Item(indent, tag, body))
    }
}

fn fence(line: &str) -> Option<(&str, &str)> {
    let line = line.trim_start();
    let ch = *line.as_bytes().first()?;
    if !matches!(ch, b'`' | b'~') {
        return None;
    }
    let n = line.bytes().take_while(|b| *b == ch).count();
    (n >= 3).then(|| (&line[..n], line[n..].trim()))
}

// Borrow the code directly, including indentation, blank lines and line endings.
// An unfinished fence spans the rest of the current stream.
fn next<'a>(input: &mut &'a str) -> Option<Block<'a>> {
    while !input.is_empty() {
        let start = *input;
        let (first, rest) = line(start);
        *input = rest;
        if first.trim().is_empty() {
            continue;
        }
        if let Some((open, language)) = fence(first) {
            while !input.is_empty() {
                let (row, tail) = line(input);
                if let Some((close, "")) = fence(row)
                    && close.starts_with(open)
                {
                    let code = &rest[..rest.len() - input.len()];
                    *input = tail;
                    return Some(Block::Code(language, code));
                }
                *input = tail;
            }
            return Some(Block::Code(language, rest));
        }
        if let Some(block) = marker(first) {
            return Some(block);
        }
        while !input.is_empty() {
            let (row, tail) = line(input);
            if row.trim().is_empty() || marker(row).is_some() || fence(row).is_some() {
                break;
            }
            *input = tail;
        }
        let paragraph = &start[..start.len() - input.len()];
        return Some(Block::Paragraph(paragraph.trim_end_matches(['\r', '\n'])));
    }
    None
}

fn inline(mut text: &str, size: f32, heading: bool) -> LayoutJob {
    let mut job = LayoutJob::default();
    let mut append = |part: &str, bold: bool, code: bool| {
        if part.is_empty() {
            return;
        }
        let font_id = if code {
            FontId::monospace(size - 1.5)
        } else if bold || heading {
            FontId::new(size, FontFamily::Name("bold".into()))
        } else {
            FontId::proportional(size)
        };
        let format = TextFormat {
            font_id,
            color: WHITE,
            line_height: Some(size + 6.),
            background: if code {
                Color32::from_gray(49)
            } else {
                Color32::TRANSPARENT
            },
            ..Default::default()
        };
        job.append(part, 0., format);
    };
    while let Some(pos) = text.find(['*', '`']) {
        append(&text[..pos], false, false);
        text = &text[pos..];
        let delimiter = if text.starts_with("**") {
            "**"
        } else {
            &text[..1]
        };
        text = &text[delimiter.len()..];
        if delimiter != "*"
            && let Some((span, tail)) = text.split_once(delimiter)
            && !span.is_empty()
        {
            append(span, delimiter == "**", delimiter == "`");
            text = tail;
        } else {
            append(delimiter, false, false);
        }
    }
    append(text, false, false);
    job
}

fn code_block(ui: &mut Ui, language: &str, source: &str) {
    Frame::new()
        .fill(Color32::from_gray(17))
        .stroke(Stroke::new(1_f32, BORDER))
        .corner_radius(10)
        .inner_margin(12)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let name = language.split_whitespace().next().unwrap_or("Code");
                ui.add_sized(
                    [(ui.available_width() - 110.).max(20.), 18.],
                    Label::new(RichText::new(name).monospace().color(MUTED))
                        .truncate()
                        .halign(Align::Min),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Copy code").clicked() {
                        ui.ctx().copy_text(source.to_owned());
                    }
                });
            });
            ui.separator();
            let body = source.strip_suffix('\n').unwrap_or(source);
            ui.add(
                Label::new(RichText::new(body).monospace().size(14.).color(WHITE))
                    .wrap()
                    .selectable(true),
            );
        });
}

pub fn show(ui: &mut Ui, mut text: &str) {
    while let Some(block) = next(&mut text) {
        match block {
            Block::Code(language, source) => code_block(ui, language, source),
            Block::Item(indent, tag, body) => {
                ui.horizontal_top(|ui| {
                    ui.add_space(6. + indent as f32 * 6.);
                    ui.add(Label::new(inline(tag, 16., false)).selectable(true));
                    ui.add(Label::new(inline(body, 16., false)).wrap().selectable(true));
                });
            }
            Block::Heading(level, body) => {
                let size = match level {
                    1 => 23.,
                    2 => 20.,
                    _ => 18.,
                };
                ui.add_space(4.);
                ui.add(Label::new(inline(body, size, true)).wrap().selectable(true));
            }
            Block::Paragraph(body) => {
                ui.add(Label::new(inline(body, 16., false)).wrap().selectable(true));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui;

    #[test]
    fn paragraphs_headings_and_lists_stay_separate() {
        let mut text = "## Results\nFirst\nsecond\n\n- one\n  * nested\n12. two\n3) three\n#tag";
        assert_eq!(next(&mut text), Some(Block::Heading(2, "Results")));
        assert_eq!(next(&mut text), Some(Block::Paragraph("First\nsecond")));
        assert_eq!(next(&mut text), Some(Block::Item(0, "•", "one")));
        assert_eq!(next(&mut text), Some(Block::Item(2, "•", "nested")));
        assert_eq!(next(&mut text), Some(Block::Item(0, "12.", "two")));
        assert_eq!(next(&mut text), Some(Block::Item(0, "3)", "three")));
        assert_eq!(next(&mut text), Some(Block::Paragraph("#tag")));
        assert_eq!(next(&mut text), None);
    }

    #[test]
    fn exact_code_body_for_copy_and_during_streaming() {
        let mut text = "````rust\r\n  **literal**\r\n```\r\n\r\n````\r\n~~~py\n  λ()";
        assert_eq!(
            next(&mut text),
            Some(Block::Code("rust", "  **literal**\r\n```\r\n\r\n"))
        );
        assert_eq!(next(&mut text), Some(Block::Code("py", "  λ()")));
        assert_eq!(next(&mut text), None);
    }

    #[test]
    fn inline_fragments_are_selectable_as_one_run_of_text() {
        let job = inline("✓ **bold** `**literal**` * **partial", 16., false);
        assert_eq!(job.text, "✓ bold **literal** * **partial");
        assert_eq!(
            job.sections[1].format.font_id.family,
            FontFamily::Name("bold".into())
        );
        assert_eq!(job.sections[3].format.font_id.family, FontFamily::Monospace);
    }

    #[test]
    fn passive_display_of_markup_fits_a_narrow_reply() {
        let ctx = egui::Context::default();
        crate::style::configure(&ctx);
        let input = format!(
            "### Heading\n![image](https://invalid.test)\n- <script>foo()</script>\n```html\n{}\n```",
            "x".repeat(150)
        );
        let output = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(300.);
                    show(ui, &input);
                    assert!(ui.min_rect().width() <= 301., "{:?}", ui.min_rect());
                });
            });
        });
        assert!(output.platform_output.commands.is_empty());
    }
}
