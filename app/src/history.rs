//! Saved run receipts. Indexing is read-only and never probes a Colab session.
mod draft;
use crate::{
    engine::Run,
    style::{self, ERROR, MUTED, WHITE},
};
use draft::Study;
use eframe::egui::{self, Align, Color32, Label, Layout, TextEdit, Ui};
use serde_json::Value;
use std::{
    collections::{HashSet, VecDeque},
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
    time::{Duration, Instant, SystemTime},
};

pub enum Choice {
    Report(Value),
    Reconnect(PathBuf),
    Duplicate(Box<Run>),
}

const MAX_FILE: u64 = 16 << 20;
const READ_BUDGET: u64 = 48 << 20;
const MAX_DIRS: usize = 256;
const MAX_NAMES: usize = 4096;
const PAGE: usize = 20;

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum Filter {
    #[default]
    All,
    Local,
    Colab,
    Studies,
    Pending,
    Issues,
}

struct Entry {
    file: PathBuf,
    updated: SystemTime,
    title: String,
    info: String,
    progress: String,
    status: String,
    colab: bool,
    pending: bool,
    issue: bool,
    study: Option<Result<Study, String>>,
}

impl Entry {
    fn matches(&self, filter: Filter, needle: &str) -> bool {
        let include = match filter {
            Filter::All => true,
            Filter::Local => !self.colab,
            Filter::Colab => self.colab,
            Filter::Studies => self.study.is_some(),
            Filter::Pending => self.pending,
            Filter::Issues => self.issue,
        };
        if !include || needle.is_empty() {
            return include;
        }
        let mut fields = vec![&*self.title, &*self.info, &*self.status, &*self.progress];
        if let Some(Ok(study)) = &self.study {
            fields.push(&study.summary);
            for (key, value) in &study.details {
                fields.extend([*key, value.as_str()]);
            }
        }
        let path = self.file.to_string_lossy();
        fields.push(&path);
        let text = fields.join(" ").to_lowercase();
        needle.split_whitespace().all(|term| text.contains(term))
    }

    fn settings(&mut self, data: &Value, budget: &mut u64) {
        if data["format"] == "rotquant-study-v1" {
            self.study =
                Some(Study::load(&self.file, data, self.colab, budget).map_err(|e| e.to_string()));
        }
    }

    fn duplicate(&self, root: &Path, run: &Run) -> io::Result<Choice> {
        let mut budget = READ_BUDGET;
        let (data, _) = read(&self.file, &mut budget)?;
        let latest = Study::load(&self.file, &data, self.colab, &mut budget)?;
        if !matches!(&self.study, Some(Ok(saved)) if *saved == latest) {
            return Err(io::Error::other("Study settings changed. Refresh history."));
        }
        Ok(Choice::Duplicate(Box::new(latest.duplicate(root, run)?)))
    }

    fn choice(&self) -> io::Result<Choice> {
        let mut budget = MAX_FILE;
        let (data, _) = read(&self.file, &mut budget)?;
        if self.pending {
            validate_receipt(&self.file, &data)?;
            if present(&self.file.with_file_name("collected.json"))
                && !colab(self.file.parent().unwrap(), &mut budget)?
                    .is_some_and(|entry| entry.pending)
            {
                return Err(io::Error::other(
                    "The local collection changed. Refresh history.",
                ));
            }
            Ok(Choice::Reconnect(self.file.clone()))
        } else {
            Ok(Choice::Report(data))
        }
    }
}

#[derive(Default)]
struct Index {
    rows: Vec<Entry>,
    skipped: usize,
    limited: bool,
    missing: Vec<PathBuf>,
}

#[derive(Default)]
pub struct History {
    roots: Vec<PathBuf>,
    index: Index,
    pending: Option<Receiver<Index>>,
    checked: Option<Instant>,
    query: String,
    filter: Filter,
    page: usize,
    error: Option<String>,
    busy: bool,
}

fn roots(root: &Path, run: &Run) -> Vec<PathBuf> {
    let mut dirs = vec![root.join("runs")];
    let output = run.output_root.trim();
    if !output.is_empty() {
        let selected = if let Some(relative) = output.strip_prefix("~/")
            && let Some(home) = std::env::var_os("HOME")
        {
            PathBuf::from(home).join(relative)
        } else {
            root.join(output)
        };
        if !dirs.contains(&selected) {
            dirs.push(selected);
        }
    }
    dirs
}

// Check every component before opening a file, including on a click after a refresh.
fn regular_path(path: &Path) -> io::Result<()> {
    for part in path
        .ancestors()
        .filter(|p| !p.as_os_str().is_empty())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        if part.symlink_metadata()?.is_symlink() {
            return Err(io::Error::other("Linked paths are excluded from history."));
        }
    }
    Ok(())
}

fn present(path: &Path) -> bool {
    !matches!(path.symlink_metadata(),Err(e) if e.kind()==io::ErrorKind::NotFound)
}

fn read(path: &Path, budget: &mut u64) -> io::Result<(Value, SystemTime)> {
    regular_path(path)?;
    if !path.symlink_metadata()?.is_file() {
        return Err(io::Error::other("Expected a regular JSON file."));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    let limit = (*budget).min(MAX_FILE);
    if !meta.is_file() || meta.len() > limit {
        return Err(io::Error::other(
            "Expected a regular JSON report within the scan limit.",
        ));
    }
    let mut raw = Vec::with_capacity(meta.len() as usize);
    file.take(limit + 1).read_to_end(&mut raw)?;
    *budget = budget.saturating_sub(raw.len() as u64);
    let data: Value = serde_json::from_slice(&raw)?;
    if raw.len() as u64 > limit || !data.is_object() {
        return Err(io::Error::other("Invalid run record."));
    }
    Ok((data, meta.modified()?))
}

fn validate_receipt(file: &Path, data: &Value) -> io::Result<()> {
    let id = data["job_id"].as_str().unwrap_or_default();
    let session = data["session"].as_str().unwrap_or_default();
    let valid_id = id.strip_prefix("rq-").is_some_and(|v| {
        v.len() == 16
            && v.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    });
    let sha = data["sha256"].as_str().unwrap_or_default();
    if data["format"] != "rotquant-colab-v1"
        || !valid_id
        || session.len() > 96
        || !session
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        || !session
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        || sha.len() != 64
        || !sha
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        || !data["ledger"]
            .as_str()
            .is_some_and(|v| Path::new(v).is_absolute())
        || !data["weights"].is_boolean()
        || !data["confirm"].is_boolean()
        || file
            .parent()
            .and_then(Path::file_name)
            .and_then(|v| v.to_str())
            != Some(id)
        || data["receipt"].as_str().map(Path::new) != Some(file)
        || !data["owned"].is_boolean()
        || (data["owned"] == true && session != id)
    {
        return Err(io::Error::other("Colab receipt does not match this job."));
    }
    Ok(())
}

fn simple_name(model: &str) -> String {
    let path = Path::new(model);
    if path.is_absolute() {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Local model")
            .into()
    } else {
        model.chars().take(110).collect()
    }
}

fn label(state: &str) -> String {
    match state {
        "running" => "Last seen running".into(),
        "passed" => "Passed".into(),
        "development_only" => "Development".into(),
        "planned" => "Inspected".into(),
        "failed" => "Failed".into(),
        "no_qualified_model" => "No qualifying export".into(),
        "budget_exhausted" => "Budget reached".into(),
        "" => "Unknown".into(),
        s => s.replace('_', " "),
    }
}

fn progress(data: &Value) -> String {
    if let Some(rows) = data["trials"]
        .as_array()
        .filter(|_| data["format"] == "rotquant-study-v1")
    {
        let mut parts = vec![format!("{} trials", rows.len())];
        if let Some(last) = rows.last() {
            if let Some(tier) = last["tier"].as_str() {
                parts.push(format!("Latest {tier}"));
            }
            if let Some(change) = last["increase"].as_f64() {
                parts.push(format!("{:+.2}% selection PPL", change * 100.));
            }
        }
        if let Some(checks) = data["confirmations"].as_array().filter(|v| !v.is_empty()) {
            parts.push(format!(
                "{} of {} confirmations passed",
                checks.iter().filter(|c| c["qualified"] == true).count(),
                checks.len()
            ));
        }
        return parts.join("   ·   ");
    }
    if let Some(change) = data["quality"]["ppl_change_percent"].as_f64() {
        return format!("{change:+.3}% held-out PPL");
    }
    data["last_step"]
        .as_str()
        .or_else(|| data["reason"].as_str())
        .unwrap_or_default()
        .chars()
        .take(180)
        .collect()
}

fn describe(
    file: PathBuf,
    data: &Value,
    updated: SystemTime,
    session: Option<&str>,
) -> Option<Entry> {
    let qwen = data["quality"]["ppl_change_percent"].is_number()
        && data["candidate"]["artifact_bytes"].is_number();
    let kind = match data["format"].as_str() {
        Some("rotquant-study-v1") => "Study",
        Some("rotquant-special-result-v1") => "Expert experiment",
        _ if qwen => "Qwen4 fidelity",
        _ if data["protocol"] == "rotquant-compress-v1"
            || data["plan_report"].is_string()
            || session.is_some() =>
        {
            "Recipe"
        }
        _ => return None,
    };
    let state = if qwen {
        if data["quality"]["confirmed_below_2_percent"] == true {
            "passed"
        } else {
            "unconfirmed"
        }
    } else {
        data["status"].as_str().unwrap_or_default()
    };
    let title = data["model"]
        .as_str()
        .filter(|m| !m.trim().is_empty())
        .map(simple_name)
        .unwrap_or_else(|| {
            if qwen {
                format!(
                    "Qwen4-35B-A3B · {:.3} GB",
                    data["candidate"]["artifact_bytes"].as_f64().unwrap() / 1e9
                )
            } else {
                "RotQuant run".into()
            }
        });
    let info = if let Some(session) = session {
        format!("Colab  ·  {session}  ·  {kind}")
    } else {
        format!("Local  ·  {kind}")
    };
    Some(Entry {
        file,
        updated,
        title,
        info,
        progress: progress(data),
        status: label(state),
        colab: session.is_some(),
        pending: false,
        study: None,
        issue: matches!(
            state,
            "failed" | "incomplete" | "no_qualified_model" | "budget_exhausted" | "unconfirmed"
        ),
    })
}

fn colab(dir: &Path, budget: &mut u64) -> io::Result<Option<Entry>> {
    let file = dir.join("receipt.json");
    let (receipt, updated) = read(&file, budget)?;
    validate_receipt(&file, &receipt)?;
    let id = receipt["job_id"].as_str().unwrap();
    let session = receipt["session"].as_str().unwrap();
    let marker = dir.join("collected.json");
    if !present(&marker) {
        return Ok(Some(Entry {
            file,
            updated,
            title: format!("Session {session}"),
            info: format!("Colab  ·  {id}"),
            progress: "No local completion receipt. Reconnect to check the remote state.".into(),
            status: "Pending collection".into(),
            pending: true,
            colab: true,
            issue: false,
            study: None,
        }));
    }
    let (saved, when) = read(&marker, budget)?;
    if ["job_id", "session", "receipt"]
        .iter()
        .any(|k| receipt[*k] != saved[*k])
    {
        return Err(io::Error::other(
            "Collection differs from the Colab receipt.",
        ));
    }
    if saved["finalized"] == false || (receipt["owned"] == true && saved["released"] != true) {
        return Ok(Some(Entry {
            file,
            updated: when,
            title: format!("Session {session}"),
            info: format!("Colab  ·  {id}"),
            progress: "Reconnect to finish local verification and any pending runtime release."
                .into(),
            status: "Pending verification".into(),
            pending: true,
            colab: true,
            issue: true,
            study: None,
        }));
    }
    match saved["state"].as_str() {
        Some("complete") => {
            let report = dir.join("output/result.json");
            let (data, changed) = read(&report, budget)?;
            let mut found = describe(report, &data, changed.max(when), Some(session));
            if let Some(row) = &mut found {
                row.settings(&data, budget);
            }
            Ok(found)
        }
        Some("failed") => Ok(Some(Entry {
            file: marker,
            updated: when,
            title: format!("Session {session}"),
            info: format!("Colab  ·  {id}"),
            progress: "Collected worker failure".into(),
            status: "Failed".into(),
            pending: false,
            colab: true,
            issue: true,
            study: None,
        })),
        _ => Err(io::Error::other("Unexpected Colab collection state.")),
    }
}

fn entry(dir: &Path, name: &str, budget: &mut u64) -> io::Result<Option<Entry>> {
    if name == "receipt.json" {
        return colab(dir, budget);
    }
    let file = dir.join(name);
    let (data, when) = read(&file, budget)?;
    if name == "summary.json" && data["plan_report"].is_string() {
        // Use the SDK's fixed paths. Never follow arbitrary paths supplied by a receipt.
        for relative in ["run/report.json", "plan/report.json"] {
            let path = dir.join(relative);
            if regular_path(path.parent().unwrap()).is_ok() && present(&path) {
                let (report, modified) = read(&path, budget)?;
                if let Some(mut row) = describe(path, &report, modified.max(when), None) {
                    if data["status"] == "failed" {
                        row.status = "Failed".into();
                        row.issue = true;
                    }
                    return Ok(Some(row));
                }
            }
        }
    }
    let Some(mut row) = describe(file, &data, when, None) else {
        return Ok(None);
    };
    row.settings(&data, budget);
    if name == "study.json" && data["status"] == "running" {
        // study.json is updated between trials. During one, read only the newest
        // in-progress report from a known tier directory.
        let next = data["trials"].as_array().map_or(0, Vec::len);
        let mut candidates = Vec::new();
        for tier in ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"] {
            for child in [format!("{next:03}-{tier}"), format!("confirm-{tier}")] {
                let parent = dir.join(&child);
                if !parent.symlink_metadata().is_ok_and(|m| m.is_dir()) {
                    continue;
                }
                let path = parent.join("report.json");
                if let Ok(meta) = path.symlink_metadata()
                    && meta.is_file()
                    && let Ok(stamp) = meta.modified()
                    && stamp >= when
                {
                    candidates.push((stamp, child, path));
                }
            }
        }
        if let Some((stamp, child, path)) = candidates.into_iter().max()
            && let Ok((report, _)) = read(&path, budget)
            && let Some(step) = report["last_step"].as_str()
        {
            row.progress = format!(
                "{child}   ·   {}",
                step.chars().take(180).collect::<String>()
            );
            row.updated = stamp;
        }
    }
    Ok(Some(row))
}

fn scan(roots: &[PathBuf]) -> Index {
    let mut out = Index::default();
    let mut seen = HashSet::new();
    for root in roots {
        let mut budget = READ_BUDGET;
        if regular_path(root).is_err() || !root.is_dir() || root.parent().is_none() {
            out.missing.push(root.clone());
            continue;
        }
        let mut queue = VecDeque::from([(root.clone(), 0)]);
        let mut names = 0;
        let mut visited = 0;
        while let Some((dir, depth)) = queue.pop_front() {
            if !seen.insert(dir.clone()) {
                continue;
            }
            if budget == 0 || visited >= MAX_DIRS {
                out.limited = true;
                break;
            }
            visited += 1;
            if let Some(name) = ["receipt.json", "study.json", "summary.json", "report.json"]
                .into_iter()
                .find(|name| present(&dir.join(name)))
            {
                match entry(&dir, name, &mut budget) {
                    Ok(Some(row)) => {
                        out.rows.push(row);
                        continue;
                    }
                    Err(_) => {
                        out.skipped += 1;
                        continue;
                    }
                    Ok(None) => (),
                }
            }
            if depth >= 3 {
                continue;
            }
            let Ok(list) = fs::read_dir(&dir) else {
                out.skipped += 1;
                continue;
            };
            let mut children = vec![];
            for item in list {
                names += 1;
                if names > MAX_NAMES {
                    out.limited = true;
                    break;
                }
                let Ok(item) = item else {
                    continue;
                };
                let name = item.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.')
                    || matches!(
                        &*name,
                        "model"
                            | "models"
                            | "weights"
                            | "checkpoints"
                            | "cache"
                            | "inputs"
                            | "node_modules"
                            | "target"
                    )
                    || !item.file_type().is_ok_and(|t| t.is_dir())
                {
                    continue;
                }
                if let Ok(modified) = item.metadata().and_then(|meta| meta.modified()) {
                    children.push((modified, item.path()));
                }
            }
            children.sort_unstable_by(|a, b| b.cmp(a));
            queue.extend(children.into_iter().map(|(_, p)| (p, depth + 1)));
        }
    }
    out.rows
        .sort_by(|a, b| b.updated.cmp(&a.updated).then(a.file.cmp(&b.file)));
    out
}

fn age(when: SystemTime) -> String {
    match when.elapsed().unwrap_or_default().as_secs() {
        0..=59 => "Just now".into(),
        n @ 60..=3599 => format!("{}m ago", n / 60),
        n @ 3600..=86399 => format!("{}h ago", n / 3600),
        n => format!("{}d ago", n / 86400),
    }
}

impl History {
    pub fn set_busy(&mut self, busy: bool) {
        self.busy = busy;
    }

    fn refresh(&mut self, ui: &Ui, paths: Vec<PathBuf>) {
        let (tx, rx) = mpsc::channel();
        self.pending = Some(rx);
        self.error = None;
        self.roots = paths.clone();
        let ctx = ui.ctx().clone();
        std::thread::spawn(move || {
            let _ = tx.send(scan(&paths));
            ctx.request_repaint();
        });
    }

    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        root: &Path,
        run: &Run,
        accent: Color32,
    ) -> Option<Choice> {
        let paths = roots(root, run);
        if self.roots != paths {
            self.index = Index::default();
            self.page = 0;
            self.refresh(ui, paths.clone());
        }
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(index) => {
                    self.index = index;
                    self.pending = None;
                    self.checked = Some(Instant::now());
                }
                Err(TryRecvError::Disconnected) => {
                    self.pending = None;
                    self.error = Some("Could not scan experiment history.".into());
                }
                Err(TryRecvError::Empty) => (),
            }
        }
        if self.pending.is_none()
            && self
                .checked
                .is_some_and(|t| t.elapsed() >= Duration::from_secs(15))
        {
            self.refresh(ui, paths.clone());
        }
        ui.ctx().request_repaint_after(Duration::from_secs(15));
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(
                    TextEdit::singleline(&mut self.query)
                        .desired_width(200.)
                        .hint_text("Model, tier or method"),
                )
                .changed()
            {
                self.page = 0;
            }
            if ui
                .add_enabled(self.pending.is_none(), egui::Button::new("Refresh"))
                .clicked()
            {
                self.refresh(ui, paths);
            }
            if self.pending.is_some() {
                ui.spinner();
            }
            ui.label(small_count(self.index.rows.len()));
        });
        ui.horizontal_wrapped(|ui| {
            for (kind, name) in [
                (Filter::All, "All"),
                (Filter::Local, "Local"),
                (Filter::Colab, "Colab"),
                (Filter::Studies, "Studies"),
                (Filter::Pending, "Pending"),
                (Filter::Issues, "Needs attention"),
            ] {
                if ui.selectable_value(&mut self.filter, kind, name).changed() {
                    self.page = 0;
                }
            }
        });
        if let Some(msg) = &self.error {
            ui.colored_label(ERROR, msg);
        }
        if self.index.limited {
            ui.label(style::small(
                "Scan limit reached. Choose a narrower output folder to see older runs.",
            ));
        }
        if self.index.skipped > 0 {
            ui.label(style::small(format!(
                "Skipped {} unreadable or invalid records.",
                self.index.skipped
            )));
        }
        for missing in &self.index.missing {
            ui.add(
                Label::new(style::small(format!(
                    "Folder unavailable · {}",
                    missing.display()
                )))
                .truncate(),
            );
        }
        let query = self.query.trim().to_lowercase();
        let matches: Vec<_> = self
            .index
            .rows
            .iter()
            .filter(|row| row.matches(self.filter, &query))
            .collect();
        if (!query.is_empty() || self.filter != Filter::All) && !matches.is_empty() {
            ui.label(style::small(format!(
                "Showing {} of {} runs",
                matches.len(),
                self.index.rows.len()
            )));
        }
        if matches.is_empty() && self.pending.is_none() {
            ui.label(style::small(if self.index.rows.is_empty() {
                "No saved runs found. Start a study or choose a results folder in Optimise."
            } else {
                "No runs match these filters."
            }));
        }
        let pages = matches.len().div_ceil(PAGE);
        self.page = self.page.min(pages.saturating_sub(1));
        if pages > 1 {
            ui.horizontal(|ui| {
                if ui
                    .add_enabled(self.page > 0, egui::Button::new("Previous"))
                    .clicked()
                {
                    self.page -= 1;
                }
                ui.label(style::small(format!("Page {} of {pages}", self.page + 1)));
                if ui
                    .add_enabled(self.page + 1 < pages, egui::Button::new("Next"))
                    .clicked()
                {
                    self.page += 1;
                }
            });
        }
        let mut choice = None;
        for row in matches.into_iter().skip(self.page * PAGE).take(PAGE) {
            ui.push_id(&row.file, |ui| {
                style::card(ui, |ui| {
                    let reusable = row.study.as_ref().is_some_and(Result::is_ok);
                    ui.horizontal(|ui| {
                        let reserved = if reusable { 250. } else { 148. };
                        ui.add_sized(
                            [(ui.available_width() - reserved).max(70.), 28.],
                            Label::new(style::bold(&row.title, 18., WHITE))
                                .truncate()
                                .halign(Align::Min),
                        )
                        .on_hover_text(&row.title);
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .button(if row.pending {
                                    "Reconnect"
                                } else {
                                    "Open report"
                                })
                                .clicked()
                            {
                                match row.choice() {
                                    Ok(value) => choice = Some(value),
                                    Err(e) => self.error = Some(e.to_string()),
                                }
                            }
                            if let Some(Ok(study)) = &row.study
                                && ui
                                    .add_enabled(!self.busy, egui::Button::new("Duplicate"))
                                    .on_disabled_hover_text(
                                        "Wait for the current job or storage operation.",
                                    )
                                    .on_hover_text(study.notice())
                                    .clicked()
                            {
                                match row.duplicate(root, run) {
                                    Ok(value) => choice = Some(value),
                                    Err(e) => self.error = Some(e.to_string()),
                                }
                            }
                        });
                    });
                    ui.horizontal_wrapped(|ui| {
                        ui.label(style::bold(
                            &row.status,
                            13.,
                            if row.issue { ERROR } else { accent },
                        ));
                        ui.label(style::small(&row.info));
                        ui.label(style::small(age(row.updated)));
                    });
                    if let Some(Ok(study)) = &row.study {
                        ui.add(Label::new(style::mono(&study.summary, MUTED)).truncate())
                            .on_hover_text(&study.summary);
                    }
                    if !row.progress.is_empty() {
                        ui.add(Label::new(style::small(&row.progress)).truncate())
                            .on_hover_text(&row.progress);
                    }
                    ui.collapsing(if reusable { "Run settings" } else { "Details" }, |ui| {
                        if let Some(study) = &row.study {
                            match study {
                                Ok(study) => {
                                    for (label, value) in &study.details {
                                        ui.horizontal(|ui| {
                                            ui.add_sized(
                                                [115., 18.],
                                                Label::new(style::small(*label)).halign(Align::Min),
                                            );
                                            ui.add(Label::new(value).truncate())
                                                .on_hover_text(value);
                                        });
                                    }
                                    ui.label(style::small(study.notice()));
                                }
                                Err(reason) => {
                                    ui.label(style::small(format!(
                                        "Cannot duplicate this study. {reason}"
                                    )));
                                }
                            }
                        }
                        let path = row.file.display().to_string();
                        ui.add(Label::new(style::mono(&path, MUTED)).truncate())
                            .on_hover_text(&path);
                    });
                })
            });
        }
        choice
    }
}

fn small_count(n: usize) -> egui::RichText {
    style::small(if n == 1 {
        "1 saved run".into()
    } else {
        format!("{n} saved runs")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Files(PathBuf);

    impl Files {
        fn new() -> Self {
            let tick = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().canonicalize().unwrap().join(format!(
                "rq-history-{}-{tick}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn write(&self, name: &str, value: &Value) -> PathBuf {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, value.to_string()).unwrap();
            path
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn study_inputs(model: &str) -> (Value, Value) {
        let report = json!({
            "format":"rotquant-study-v1","model":model,"output_dir":"/content/results/study-abc",
            "tiers":["RQ1","RQ4"],"rounds":4,"status":"development_only","trials":[],
        });
        let effective = json!({
            "format":"rotquant-recipe-v1","model":model,"data":"/datasets/dev.jsonl",
            "holdout_data":"/private/old-confirmation","holdout_ledger":"/private/old.sqlite",
            "output_root":"/private/old-run","cache_dir":"/private/cache",
            "settings":{"method":"gptq","target_device":"cuda","max_bytes":2_750_000_000_u64,
                "max_ppl_increase":0.02,"context_length":4096,"compute_budget":1800,
                "prior_checkpoint":"/private/old-checkpoint","prior_sha256":"f".repeat(64),
                "reuse_text":"/private/reuse","bits":["ternary",3,4],"seed":39,"private_setting":"private"},
        });
        (report, effective)
    }

    #[test]
    fn duplicate_is_a_new_offline_draft_and_preserves_the_receipt() {
        let files = Files::new();
        let (study, effective) = study_inputs("/models/Qwen");
        let source = files.write("runs/study-abc/study.json", &study);
        let config = files.write("runs/study-abc/effective.json", &effective);
        let mut current = Run {
            output_root: "next".into(),
            cache_dir: "here".into(),
            holdout_ledger: "history.sqlite".into(),
            confirm: true,
            holdout_data: "consumed".into(),
            ..Default::default()
        };
        current.colab.enabled = true;
        current.colab.session = "previous".into();
        current.colab.new_gpu = Some("G4");
        current.colab.weights = true;
        current.colab.upload_model = true;
        current.colab.volume = crate::engine::Volume::Drive;
        current.colab.volume_model = Some("last".into());
        let index = scan(&roots(&files.0, &current));
        let row = &index.rows[0];
        assert!(row.matches(Filter::Studies, "rq1 gptq 4096 qwen"));
        assert!(!row.matches(Filter::Studies, "rq6 qwen"));
        assert!(!files.0.join("runs/studio-recipes").exists());
        let Choice::Duplicate(draft) = row.duplicate(&files.0, &current).unwrap() else {
            panic!()
        };
        assert!(draft.offline && !draft.confirm && draft.holdout_data.is_empty());
        assert!(!draft.colab.enabled && !draft.colab.upload_model && !draft.colab.weights);
        assert!(draft.colab.new_gpu.is_none() && draft.colab.session.is_empty());
        assert!(
            draft.colab.volume_model.is_none()
                && draft.colab.volume == crate::engine::Volume::Runtime
        );
        assert_eq!(draft.output_root, "next");
        assert_eq!(draft.holdout_ledger, "history.sqlite");
        assert_eq!(draft.cache_dir, "here");
        assert_eq!(draft.tiers, ["RQ1", "RQ4"]);
        assert_eq!(draft.rounds, 4);
        assert_eq!(draft.model, "/models/Qwen");
        assert_eq!(draft.data, "/datasets/dev.jsonl");
        let raw = fs::read_to_string(&draft.recipe).unwrap();
        let copy: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(copy["settings"]["seed"], 39);
        assert_eq!(copy["settings"]["max_bytes"], 2_750_000_000_u64);
        assert!(!raw.contains("private") && !raw.contains("holdout") && !raw.contains("prior_"));
        let Choice::Duplicate(next) = row.duplicate(&files.0, &current).unwrap() else {
            panic!()
        };
        assert_ne!(draft.recipe, next.recipe);
        assert_eq!(fs::read_to_string(&draft.recipe).unwrap(), raw);
        assert_eq!(fs::read_to_string(source).unwrap(), study.to_string());
        assert_eq!(fs::read_to_string(config).unwrap(), effective.to_string());
        assert!(current.colab.enabled && current.confirm);
    }

    #[test]
    fn collected_study_keeps_a_hub_revision_without_remote_paths_or_permissions() {
        let files = Files::new();
        let id = "rq-0123456789abcdef";
        let mut receipt = json!({"format":"rotquant-colab-v1","owned":false,"weights":true,"confirm":true,
            "job_id":id,"session":"previous","ledger":files.0.join("held.sqlite"),"sha256":"a".repeat(64),
            "receipt":files.0.join(id).join("receipt.json")});
        files.write(&format!("{id}/receipt.json"), &receipt);
        receipt["state"] = json!("complete");
        files.write(&format!("{id}/collected.json"), &receipt);
        for model in ["Qwen/Qwen4", "/content/job/model"] {
            let (mut report, effective) = study_inputs(model);
            if !model.starts_with('/') {
                report["revision"] = json!("f".repeat(40));
            }
            let base = format!("{id}/output");
            files.write(&format!("{base}/result.json"), &report);
            files.write(&format!("{base}/results/study-abc/study.json"), &report);
            files.write(
                &format!("{base}/results/study-abc/effective.json"),
                &effective,
            );
            let index = scan(std::slice::from_ref(&files.0));
            let row = &index.rows[0];
            assert!(row.matches(Filter::Colab, "previous rq4"));
            let Choice::Duplicate(draft) = row.duplicate(&files.0, &Run::default()).unwrap() else {
                panic!()
            };
            assert!(
                !draft.colab.enabled
                    && !draft.confirm
                    && draft.data.is_empty()
                    && draft.model.is_empty()
            );
            let raw = fs::read_to_string(&draft.recipe).unwrap();
            assert!(!raw.contains("/content/") && !raw.contains("previous"));
            let recipe: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(recipe["settings"]["target_device"], "auto");
            if !model.starts_with('/') {
                assert_eq!(recipe["model"], model);
                assert_eq!(recipe["revision"], report["revision"]);
            } else {
                assert_eq!(recipe["model"], "<choose a model>");
            }
        }
    }

    #[test]
    fn changing_or_invalid_settings_keep_the_report_readable_without_a_copy() {
        let files = Files::new();
        let (mut study, mut settings) = study_inputs("/models/Qwen");
        files.write("study-abc/study.json", &study);
        files.write("study-abc/effective.json", &settings);
        let roots = std::slice::from_ref(&files.0);
        let index = scan(roots);
        settings["settings"]["seed"] = json!(0);
        files.write("study-abc/effective.json", &settings);
        assert!(index.rows[0].duplicate(&files.0, &Run::default()).is_err());
        for (field, value) in [
            ("tiers", json!(["RQ1", "RQ1"])),
            ("rounds", json!(33)),
            ("model", json!("Other")),
        ] {
            let before = study[field].take();
            study[field] = value;
            files.write("study-abc/study.json", &study);
            let entry = scan(roots);
            assert!(matches!(entry.rows[0].study, Some(Err(_))));
            assert!(matches!(entry.rows[0].choice(), Ok(Choice::Report(_))));
            study[field] = before;
        }
        assert!(!files.0.join("runs").exists());
    }

    #[cfg(unix)]
    #[test]
    fn duplicate_never_follows_recipe_or_destination_links() {
        use std::os::unix::fs::symlink;
        let files = Files::new();
        let (report, effective) = study_inputs("/models/local");
        files.write("runs/study-abc/study.json", &report);
        let safe = files.write("other/recipe.json", &effective);
        let input = files.0.join("runs/study-abc/recipe.json");
        symlink(&safe, &input).unwrap();
        let paths = [files.0.join("runs")];
        assert!(matches!(scan(&paths).rows[0].study, Some(Err(_))));
        fs::remove_file(&input).unwrap();
        files.write("runs/study-abc/recipe.json", &effective);
        symlink(safe.parent().unwrap(), files.0.join("runs/studio-recipes")).unwrap();
        let index = scan(&paths);
        assert!(matches!(index.rows[0].study, Some(Ok(_))));
        assert!(index.rows[0].duplicate(&files.0, &Run::default()).is_err());
        assert_eq!(fs::read_dir(safe.parent().unwrap()).unwrap().count(), 1);
    }

    #[test]
    fn scans_both_roots_newest_first_and_skips_duplicate_nested_reports() {
        let files = Files::new();
        let run = Run {
            output_root: "custom".into(),
            ..Default::default()
        };
        let study = json!({"format":"rotquant-study-v1","status":"development_only","model":"org/Example",
            "trials":[{"number":0,"tier":"RQ1","increase":0.0123}]});
        let path = files.write("runs/group/studies/study-a/study.json", &study);
        fs::File::open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        let report =
            json!({"protocol":"rotquant-compress-v1","status":"planned","model":"org/Other"});
        files.write("runs/group/studies/study-a/000-RQ1/report.json", &report);
        files.write(
            "custom/sdk/summary.json",
            &json!({"status":"planned","plan_report":"/untrusted"}),
        );
        files.write("custom/sdk/plan/report.json", &report);
        let index = scan(&roots(&files.0, &run));
        assert_eq!(index.rows.len(), 2);
        assert_eq!(index.rows[0].title, "org/Other");
        assert!(matches!(index.rows[0].choice().unwrap(),Choice::Report(v) if v==report));
        let row = &index.rows[1];
        assert!(row.matches(Filter::Local, "example") && !row.matches(Filter::Pending, ""));
        assert_eq!(row.status, "Development");
        assert!(row.progress.contains("+1.23%"));
        assert_eq!(fs::read_to_string(path).unwrap(), study.to_string());
    }

    #[test]
    fn only_outstanding_receipts_can_reconnect() {
        let files = Files::new();
        let id = "rq-0123456789abcdef";
        let name = format!("{id}/receipt.json");
        let mut receipt = json!({"format":"rotquant-colab-v1","owned":false,"weights":false,"confirm":false,
            "job_id":id,"session":"T4-test","ledger":files.0.join("held.sqlite"),"sha256":"a".repeat(64),
            "receipt":files.0.join(&name)});
        let path = files.write(&name, &receipt);
        let paths = std::slice::from_ref(&files.0);
        let index = scan(paths);
        let row = &index.rows[0];
        assert!(row.matches(Filter::Pending, "t4-test"));
        assert!(matches!(row.choice().unwrap(),Choice::Reconnect(v) if v==path));
        receipt["state"] = json!("complete");
        files.write(&format!("{id}/collected.json"), &receipt);
        assert!(row.choice().is_err());
        let data = json!({"format":"rotquant-study-v1","model":"example/model","status":"passed","trials":[]});
        files.write(&format!("{id}/output/result.json"), &data);
        let index = scan(paths);
        assert_eq!(index.rows.len(), 1);
        assert!(index.rows[0].matches(Filter::Colab, "example"));
        assert!(!index.rows[0].pending);
        assert!(matches!(index.rows[0].choice().unwrap(),Choice::Report(v) if v==data));
        receipt["finalized"] = json!(false);
        files.write(&format!("{id}/collected.json"), &receipt);
        let partial = scan(paths);
        assert!(partial.rows[0].matches(Filter::Pending, "t4-test"));
        assert!(matches!(partial.rows[0].choice().unwrap(),Choice::Reconnect(v) if v==path));
        receipt["session"] = json!("different");
        files.write(&format!("{id}/collected.json"), &receipt);
        let invalid = scan(paths);
        assert_eq!(invalid.skipped, 1);
        assert!(invalid.rows.is_empty());
    }

    #[test]
    fn shows_active_step_without_scanning_every_trial() {
        let files = Files::new();
        files.write(
            "study-a/study.json",
            &json!({"format":"rotquant-study-v1","model":"model","trials":[],"status":"running"}),
        );
        files.write(
            "study-a/000-RQ1/report.json",
            &json!({"last_step":"Fitting rotations"}),
        );
        let index = scan(std::slice::from_ref(&files.0));
        assert_eq!(index.rows.len(), 1);
        assert!(index.rows[0].progress.contains("Fitting rotations"));
        assert_eq!(index.rows[0].status, "Last seen running");
    }

    #[cfg(unix)]
    #[test]
    fn large_invalid_and_linked_reports_are_not_opened() {
        use std::os::unix::fs::symlink;
        let files = Files::new();
        let source = files.write(
            "other/known.json",
            &json!({"protocol":"rotquant-compress-v1","status":"passed"}),
        );
        let base = files.0.join("runs");
        let report = files.write("runs/too-big/report.json", &json!({}));
        fs::File::options()
            .write(true)
            .open(report)
            .unwrap()
            .set_len(MAX_FILE + 1)
            .unwrap();
        let invalid = files.write("runs/invalid/report.json", &json!({}));
        fs::write(invalid, "{").unwrap();
        symlink(files.0.join("other"), base.join("other")).unwrap();
        let actual = files.write(
            "runs/legit/report.json",
            &json!({"protocol":"rotquant-compress-v1","status":"failed"}),
        );
        let index = scan(std::slice::from_ref(&base));
        assert_eq!(index.skipped, 2);
        assert_eq!(index.rows.len(), 1);
        assert!(index.rows[0].matches(Filter::Issues, ""));
        fs::remove_file(&actual).unwrap();
        symlink(&source, &actual).unwrap();
        assert!(index.rows[0].choice().is_err());
        assert!(scan(std::slice::from_ref(&base)).rows.is_empty());
        assert!(read(&base.join("other/known.json"), &mut 4096).is_err());
    }

    #[test]
    fn history_renders_headless_in_a_narrow_workspace() {
        let ctx = egui::Context::default();
        style::configure(&ctx);
        let root = Path::new("/test");
        let run = Run::default();
        let mut view = History {
            roots: roots(root, &run),
            checked: Some(Instant::now()),
            ..Default::default()
        };
        let row = describe(
            root.join("report.json"),
            &json!({"protocol":"rotquant-compress-v1","model":"a".repeat(110),"status":"planned"}),
            SystemTime::now(),
            None,
        )
        .unwrap();
        view.index.rows.push(row);
        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(570.);
                    assert!(view.show(ui, root, &run, WHITE).is_none());
                    assert!(ui.min_rect().width() <= 571., "{:?}", ui.min_rect());
                });
            });
        });
    }
}
