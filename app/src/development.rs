//! On-demand, local format check for development text. Only the Python study
//! can check the model's token windows, ledger and actual split selection.
use crate::style::{ERROR, small};
use eframe::egui::{Button, Ui};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::HashSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::mpsc,
};

const MAX_BYTES: u64 = 4 << 20;
const MAX_ROWS: usize = 32_768;
const TOO_BIG: &str =
    "This optional check covers up to 4 MiB and 32,768 documents. Check a smaller sample.";

type Report = Result<String, String>;

#[derive(Default)]
pub struct Development {
    path: PathBuf,
    pending: Option<mpsc::Receiver<(PathBuf, Report)>>,
    last: Option<Report>,
}

impl Development {
    pub fn show(&mut self, ui: &mut Ui, path: &Path) {
        if self.path != path {
            self.path = path.to_owned();
            self.last = None;
        }
        if let Some(rx) = &self.pending {
            use mpsc::TryRecvError;
            match rx.try_recv() {
                Ok((checked, result)) => {
                    self.pending = None;
                    if checked == path {
                        self.last = Some(result);
                    }
                }
                Err(TryRecvError::Disconnected) => {
                    self.pending = None;
                    self.last = Some(Err("File check stopped. Please retry.".into()));
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(self.pending.is_none(), Button::new("Check file"))
                .on_hover_text("Check development text locally, up to 4 MiB. No model or upload.")
                .clicked()
            {
                let (tx, rx) = mpsc::channel();
                let path = path.to_owned();
                let ctx = ui.ctx().clone();
                self.last = None;
                self.pending = Some(rx);
                std::thread::spawn(move || {
                    let result = check(&path);
                    let _ = tx.send((path, result));
                    ctx.request_repaint();
                });
            }
            if self.pending.is_some() {
                ui.spinner();
                ui.label(small("Checking development text…"));
            } else if self.last.is_none() {
                ui.label(small("Optional local check of document format and splits."));
            }
        });
        if let Some(report) = &self.last {
            ui.label(match report {
                Ok(summary) => small(summary),
                Err(reason) => small(reason).color(ERROR),
            });
        }
    }
}

fn check(path: &Path) -> Report {
    let jsonl = match path.extension().and_then(|s| s.to_str()) {
        Some(s) if s.eq_ignore_ascii_case("jsonl") => true,
        Some(s) if s.eq_ignore_ascii_case("txt") => false,
        _ => return Err("Choose a .jsonl or .txt development file.".into()),
    };
    let unreadable = |_| "Cannot open the development file. Check its location and permissions.";
    if !path.symlink_metadata().map_err(unreadable)?.is_file() {
        return Err(
            "Choose a regular development file. This check skips folders and symbolic links."
                .into(),
        );
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).map_err(unreadable)?;
    let info = file.metadata().map_err(unreadable)?;
    if !info.is_file() || info.len() > MAX_BYTES {
        return Err(TOO_BIG.into());
    }
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(unreadable)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(TOO_BIG.into());
    }
    let source = std::str::from_utf8(&bytes).map_err(|_| "Save the development file as UTF-8.")?;
    parse(source, jsonl)
}

// A missing split requests automatic assignment. An explicit null is invalid.
fn split<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

#[derive(Deserialize)]
struct Row {
    text: String,
    #[serde(default, deserialize_with = "split")]
    split: Option<String>,
    id: Option<Value>,
    source_row: Option<Value>,
}

// Match _documents and make_splits(development_only=True) in rotquant/auto_eval.py.
fn parse(source: &str, jsonl: bool) -> Report {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let source = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut seen = HashSet::new();
    let mut ids = HashSet::new();
    let (mut calibration, mut selection, mut auto, mut ignored) = (0, 0, 0, 0);
    let mut paragraph = String::new();
    for (index, line) in source.lines().chain([""]).enumerate() {
        let n = index + 1;
        let text = if jsonl {
            if line.trim().is_empty() {
                continue;
            }
            if seen.len() + ignored >= MAX_ROWS {
                return Err(TOO_BIG.into());
            }
            if line.len() > 256 * 1024 {
                return Err(format!(
                    "Line {n} exceeds the 256 KiB JSONL preview limit. Check a smaller sample."
                ));
            }
            if !line.trim_start().starts_with('{') {
                return Err(format!(
                    "Line {n} must contain one JSON object with a text string."
                ));
            }
            let row: Row = serde_json::from_str(line).map_err(|_| format!(
                "Line {n} needs a JSON object with a text string. Use calibration or selection for split, or omit it."
            ))?;
            for (field, id) in [("id", row.id), ("source_row", row.source_row)] {
                if let Some(value) = id {
                    let key = match value {
                        Value::String(s) => s,
                        Value::Bool(true) => "True".into(),
                        Value::Bool(false) => "False".into(),
                        v => v.to_string(),
                    };
                    if !ids.insert((field, key)) {
                        return Err(format!(
                            "Line {n} repeats an earlier {field}. Use unique values."
                        ));
                    }
                }
            }
            match row.split.as_deref() {
                Some("calibration") => calibration += 1,
                Some("selection") => selection += 1,
                None => auto += 1,
                Some("test" | "long_test") => {
                    ignored += 1;
                    continue;
                }
                _ => {
                    return Err(format!(
                        "Line {n} has an unknown split. Use calibration or selection, or omit split."
                    ));
                }
            }
            row.text
        } else {
            if !line.trim().is_empty() {
                paragraph.push_str(line);
                paragraph.push(' ');
                continue;
            }
            if paragraph.is_empty() {
                continue;
            }
            auto += 1;
            if auto > MAX_ROWS {
                return Err(TOO_BIG.into());
            }
            std::mem::take(&mut paragraph)
        };
        let mut normalized = String::with_capacity(text.len());
        for word in text.split_whitespace() {
            normalized.push_str(word);
            normalized.push(' ');
        }
        if normalized.is_empty() {
            return Err(format!(
                "Line {n} has empty text. Supply a complete document."
            ));
        }
        if !seen.insert(normalized) {
            return Err(if jsonl {
                format!("Line {n} repeats an earlier document. Use distinct text.")
            } else {
                format!("Document {auto} repeats an earlier paragraph. Use distinct text.")
            });
        }
    }
    let missing = usize::from(calibration == 0) + usize::from(selection == 0);
    if auto < missing {
        return Err(if ignored > 0 && seen.is_empty() {
            "Only test rows found. Choose a development file for calibration and selection."
        } else if jsonl {
            "Use at least two distinct documents. Include calibration and selection, or omit split."
        } else {
            "Use at least two distinct documents separated by a blank line."
        }
        .into());
    }
    let mut summary = format!("Last check · {} development documents", seen.len());
    if calibration == 0 && selection == 0 {
        summary.push_str(" · Automatic splits.");
    } else {
        summary.push_str(&format!(
            " · {calibration} calibration · {selection} selection · {auto} unlabelled."
        ));
    }
    if ignored > 0 {
        summary.push_str(&format!(" Ignored {ignored} test rows."));
    }
    summary.push_str(" The study checks token lengths.");
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendering_is_opt_in_and_discards_late_results_for_another_file() {
        let ctx = eframe::egui::Context::default();
        let mut preview = Development::default();
        let draw = |state: &mut Development, path: &str| {
            let _ = ctx.run(Default::default(), |ctx| {
                eframe::egui::CentralPanel::default().show(ctx, |ui| {
                    state.show(ui, Path::new(path));
                });
            });
        };
        draw(&mut preview, "old.txt");
        assert!(preview.pending.is_none() && preview.last.is_none());
        let (tx, rx) = mpsc::channel();
        preview.pending = Some(rx);
        tx.send(("old.txt".into(), Ok("Stale".into()))).unwrap();
        draw(&mut preview, "new.txt");
        assert!(preview.pending.is_none() && preview.last.is_none());
    }

    #[test]
    fn text_uses_blank_lines_instead_of_line_count() {
        let sample = "\u{feff}One paragraph\r\ncontinues here\r\n \t\r\nSecond paragraph";
        assert!(
            parse(sample, false)
                .unwrap()
                .contains("2 development documents · Automatic splits")
        );
        for bad in ["", " \n\n", "First line\nSecond line"] {
            assert!(parse(bad, false).unwrap_err().contains("blank line"));
        }
        assert!(
            parse("A\tparagraph\r\rA   paragraph", false)
                .unwrap_err()
                .contains("repeats")
        );
    }

    #[test]
    fn unlabelled_rows_fill_empty_development_splits() {
        let first = r#"{"text":"A real example","split":"calibration"}"#;
        let second = r#"{"text":"Another document","split":"calibration"}"#;
        let auto = r#"{"text":"Other text goes here"}"#;
        assert!(parse(&format!("{first}\n{second}"), true).is_err());
        let report = parse(&format!("\u{feff}{first}\n\n{auto}"), true).unwrap();
        assert!(report.contains("1 calibration") && report.contains("1 unlabelled"));
        let report = parse(
            &format!("{first}\n{}", second.replace("calibration", "selection")),
            true,
        )
        .unwrap();
        assert!(report.contains("1 selection"));
    }

    #[test]
    fn test_rows_do_not_count_as_development() {
        let tests = r#"{"split":"test","text":"Other work"}
{"split":"long_test","text":"Separate document"}"#;
        assert!(parse(tests, true).unwrap_err().contains("Only test rows"));
        let sample = format!(
            "{tests}\n{}",
            r#"{"text":"First document"}
{"text":"Next document"}"#
        );
        let report = parse(&sample, true).unwrap();
        assert!(report.contains("2 development") && report.contains("Ignored 2"));
    }

    #[test]
    fn rejects_bad_rows_with_line_numbers_and_without_echoing_the_data() {
        for row in [
            "secret",
            r#"["secret","calibration",null,null]"#,
            r#"{"text":["secret"]}"#,
            r#"{"text":"  ","id":"secret"}"#,
            r#"{"text":"secret","split":"validation"}"#,
            r#"{"text":"secret","split":null}"#,
            r#"{"text":"secret","text":"duplicate key"}"#,
        ] {
            let reason = parse(&format!("\n{row}"), true).unwrap_err();
            assert!(
                reason.contains("Line 2") && !reason.contains("secret"),
                "{reason}"
            );
        }
    }

    #[test]
    fn checks_normalised_text_and_optional_ids_across_splits() {
        let first = r#"{"id":13,"source_row":14,"text":"First sentence"}"#;
        for (row, reason) in [
            (r#"{"text":"First   sentence"}"#, "document"),
            (r#"{"text":"Different sentence","id":"13"}"#, "id"),
            (
                r#"{"text":"Held out text","source_row":14,"split":"test"}"#,
                "source_row",
            ),
        ] {
            assert!(
                parse(&format!("{first}\n{row}"), true)
                    .unwrap_err()
                    .contains(reason)
            );
        }
    }

    #[test]
    fn manual_check_is_bounded_and_only_reads_regular_text_files() {
        let temp = std::env::temp_dir().join(format!(
            "rq-dev-check-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&temp).unwrap();
        let file = temp.join("examples.TXT");
        assert!(check(&file).unwrap_err().contains("Cannot open"));
        assert!(check(&temp.join("a.csv")).unwrap_err().contains(".jsonl"));
        fs::write(&file, [0xff]).unwrap();
        assert!(check(&file).unwrap_err().contains("UTF-8"));
        fs::write(&file, "First sentence\n\nSecond sentence").unwrap();
        assert!(check(&file).is_ok());
        #[cfg(unix)]
        {
            let link = temp.join("alias.txt");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert!(check(&link).unwrap_err().contains("symbolic link"));
        }
        fs::File::create(&file)
            .unwrap()
            .set_len(MAX_BYTES + 1)
            .unwrap();
        assert_eq!(check(&file).unwrap_err(), TOO_BIG);
        fs::remove_dir_all(temp).unwrap();
        assert!(
            parse(&"x".repeat(256 * 1024 + 1), true)
                .unwrap_err()
                .contains("preview limit")
        );
    }
}
