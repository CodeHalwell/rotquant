//! One agent session may narrow the chosen tiers and start one frozen study.
//! It never supplies process arguments, local file paths, or confirmation data.
use crate::{
    acp, adapter,
    engine::{Engine, Kind, Run},
    planning::{Planner, expand},
    style::*,
};
use eframe::egui::*;
use serde_json::{Value, json};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

struct Task {
    dir: PathBuf,
    run: Run,
    summary: Summary,
    started: bool,
    finished: bool,
}
struct Request {
    title: String,
    details: String,
    options: Vec<(String, String)>,
}

pub struct Assignment {
    planning: bool,
    assistant: crate::recipe_agent::Assistant,
    review_error: Option<String>,
    providers: Vec<adapter::Adapter>,
    selected: usize,
    program: String,
    brief: String,
    client: Option<acp::Client>,
    task: Option<Task>,
    approval: Option<Request>,
    transcript: String,
    message: String,
    preview: Option<(Value, Summary)>,
    last_frame: u64,
    open_optimise: bool,
}

impl Default for Assignment {
    fn default() -> Self {
        Self {
            planning: true,
            assistant: Default::default(),
            review_error: None,
            providers: adapter::discover(),
            selected: 0,
            program: String::new(),
            brief: "Compare the selected tiers against my limits. Recommend the best fit and the next experiment.".into(),
            client: None,
            task: None,
            approval: None,
            transcript: String::new(),
            message: String::new(),
            preview: None,
            last_frame: 0,
            open_optimise: false,
        }
    }
}

struct Summary {
    recipe: String,
    model: Input,
    data: Input,
    limits: String,
    issue: Option<String>,
}

fn recipe_name(recipe: &str) -> &'static str {
    match recipe {
        s if s.contains("/studio-examples/") => "CPU sample",
        "recipes/local-dense.json" => "Local decoder",
        "recipes/qwen35-4b.json" => "Qwen3.5 4B",
        "recipes/local-smoke.json" => "CPU check · your model",
        "" => "Choose a recipe",
        _ => "Custom recipe",
    }
}

struct Input {
    label: String,
    path: Option<PathBuf>,
}

impl Input {
    fn text(label: &str) -> Self {
        Self {
            label: label.into(),
            path: None,
        }
    }

    fn location(path: PathBuf, missing: Option<&str>) -> Self {
        let label = missing
            .or_else(|| path.file_name()?.to_str())
            .unwrap_or("Selected folder")
            .to_owned();
        Self {
            label,
            path: Some(path),
        }
    }

    fn model(run: &Run, root: &Path, source: &str) -> Self {
        if run.colab.enabled && run.colab.volume_model.is_some() {
            return match run.volume_model_path() {
                Ok(Some(path)) => Self::location(path.into(), None),
                _ => Self::text("Choose a mounted model"),
            };
        }
        let missing = "Choose a model folder";
        if source.is_empty() || source.contains('<') {
            return Self::text(missing);
        }
        let path = expand(root, source);
        let local = Path::new(source).is_absolute()
            || source.starts_with("~/")
            || source.starts_with("./")
            || source.starts_with("../")
            || (!run.colab.enabled && !run.model.trim().is_empty())
            || path.is_dir();
        if !local {
            // Keep the publisher and name visible for a Hub model.
            return Self::text(source);
        }
        let absent = !path.join("config.json").is_file();
        Self::location(path, absent.then_some(missing))
    }

    fn data(root: &Path, source: &str, offline: bool) -> Self {
        let missing = "Choose development text (.txt or .jsonl)";
        if source.is_empty() {
            return Self::text(if offline {
                missing
            } else {
                "WikiText-2 (default)"
            });
        }
        let path = expand(root, source);
        let present = path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0);
        Self::location(path, (!present).then_some(missing))
    }
}

fn review_key(run: &Run, planner: &Planner) -> Value {
    let cloud = &run.colab;
    json!([
        run.recipe,
        run.model,
        run.data,
        run.holdout_data,
        run.confirm,
        run.offline,
        run.tiers,
        run.rounds,
        run.output_root,
        run.holdout_ledger,
        run.cache_dir,
        planner.limits(),
        cloud.enabled,
        cloud.session,
        cloud.new_gpu,
        cloud.offline,
        cloud.upload_model,
        cloud.volume_model,
        cloud.volume_path(),
        cloud.weights
    ])
}

impl Summary {
    fn check(run: &Run, planner: &Planner, root: &Path) -> Self {
        let recipe = run.recipe.trim();
        let ready = if run.colab.enabled && run.colab.existing_session().is_err() {
            Err(
                "In Optimise, choose an existing Colab session. Agents cannot create a runtime."
                    .into(),
            )
        } else {
            planner.readiness(run, root)
        };
        // A missing folder should still leave the recipe's intended inputs visible.
        let issue = ready.as_ref().err().cloned();
        let raw = ready.unwrap_or_else(|_| {
            planner
                .snapshot(run, &expand(root, recipe))
                .unwrap_or_default()
        });
        let value = |typed: &str, key: &str| {
            if !typed.trim().is_empty() {
                typed.trim().to_owned()
            } else {
                raw[key]
                    .as_str()
                    .filter(|v| !v.is_empty())
                    .unwrap_or_default()
                    .to_owned()
            }
        };
        let model = Input::model(run, root, &value(&run.model, "model"));
        let offline = if run.colab.enabled {
            run.colab.offline || run.colab.volume_model.is_some()
        } else {
            run.offline
        };
        let data = if raw["smoke"] == true {
            Input::text("Built-in sample text")
        } else {
            Input::data(
                root,
                &value(&run.data, "data"),
                offline || raw["offline"] == true || raw.is_null(),
            )
        };
        let limits = if raw.is_object() {
            Planner::targets(&raw)
        } else {
            "Review recipe limits in Optimise".into()
        };
        Self {
            recipe: recipe.into(),
            model,
            data,
            limits,
            issue,
        }
    }

    fn show(&self, ui: &mut Ui, run: &Run) {
        let backend = if run.colab.enabled {
            format!("Colab · {}", run.colab.session.trim())
        } else {
            "Local".into()
        };
        let tiers = if run.tiers.is_empty() {
            "No tiers".into()
        } else {
            run.tiers.join(", ")
        };
        let mode = if run.confirm {
            "Fresh confirmation enabled"
        } else {
            "Development only"
        };
        let recipe = recipe_name(&self.recipe);
        let rounds = if run.rounds == 1 {
            "1 round".into()
        } else {
            format!("{} rounds", run.rounds)
        };
        ui.label(small(format!(
            "{recipe}   ·   {backend}   ·   {tiers}   ·   {rounds} per tier"
        )))
        .on_hover_text(&self.recipe);
        for (label, input) in [("Model", &self.model), ("Data", &self.data)] {
            ui.horizontal(|ui| {
                ui.add_sized([55., 20.], Label::new(small(label)).halign(Align::Min));
                let row = ui.add(Label::new(&input.label).wrap().selectable(true));
                if let Some(path) = &input.path {
                    row.on_hover_text(path.display().to_string());
                }
            });
        }
        ui.label(small(format!("{}   ·   {mode}", self.limits)));
        if run.colab.enabled {
            let transfer = if run.colab.volume_model.is_some() {
                "Mounted model · offline"
            } else if run.colab.upload_model {
                "Local upload enabled"
            } else {
                "Hub model"
            };
            let archive = match &run.colab.volume {
                crate::engine::Volume::Runtime => "Runtime disk only",
                crate::engine::Volume::Drive => "Google Drive",
                crate::engine::Volume::Custom(_) => "Mounted storage",
            };
            let row = ui.label(small(format!("{transfer}   ·   {archive}")));
            if let Ok(Some(path)) = run.colab.volume_path() {
                row.on_hover_text(path);
            }
        }
        if let Some(issue) = &self.issue {
            ui.colored_label(ERROR, issue);
        }
    }
}

fn executable(provider: &adapter::Adapter, program: &str) -> Result<PathBuf, String> {
    let path = if program.trim().is_empty() {
        provider
            .path
            .clone()
            .ok_or("Install the adapter, then refresh.")?
    } else {
        PathBuf::from(program.trim())
    };
    if !path.is_absolute() || !path.is_file() {
        return Err("Choose the full path to the installed adapter executable.".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if !path
            .metadata()
            .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
        {
            return Err("Choose an executable adapter file.".into());
        }
    }
    Ok(path)
}

fn snapshot(dir: &Path, value: &Value) -> io::Result<()> {
    let tmp = dir.join("state.tmp");
    fs::write(&tmp, serde_json::to_vec(value)?)?;
    fs::rename(tmp, dir.join("state.json"))
}
fn validate(run: &Run, value: &Value) -> Result<Run, String> {
    let tiers: Vec<String> =
        serde_json::from_value(value["tiers"].clone()).map_err(|_| "Expected tier choices")?;
    if tiers.is_empty()
        || tiers
            .iter()
            .enumerate()
            .any(|(i, t)| !run.tiers.contains(t) || tiers[..i].contains(t))
    {
        return Err("The agent requested tiers outside the assignment.".into());
    }
    let mut r = run.clone();
    r.tiers = tiers;
    Ok(r)
}

// Read only the public knobs from the stored assignment. Defaults mirror
// CompressionConfig, even for a recipe that leaves its settings empty.
fn scope(run: &Run, settings: &Value) -> Result<Value, String> {
    let budget = |key: &str, default: f64| match settings.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|n| *n > 0.)
            .ok_or_else(|| format!("Invalid {key}")),
    };
    let cap = |key: &str| match &settings[key] {
        Value::Null => Ok(None),
        v => v
            .as_u64()
            .filter(|n| *n > 0)
            .map(Some)
            .ok_or_else(|| format!("Invalid {key}")),
    };
    let max_bytes = cap("max_bytes")?;
    let objective = match settings.get("objective") {
        None => "smallest",
        Some(v) if v == "smallest" => "smallest",
        Some(v) if v == "quality" && max_bytes.is_some() => "quality",
        _ => return Err("Choose a valid objective and file limit in Optimise.".into()),
    };
    Ok(json!({
        "tiers":run.tiers, "rounds":run.rounds,
        "backend":if run.colab.enabled {"Colab"} else {"Local"},
        "objective":objective, "max_bytes":max_bytes, "max_vram":cap("max_vram")?,
        "max_ppl_increase":budget("max_ppl_increase", 0.02)?,
        "compute_budget":budget("compute_budget", 3600.)?,
    }))
}

// Mirror auto_repetition.summary for development data. Even prompt IDs come
// from a fixed local vocabulary. Never forward rows, generations or hashes.
fn repetition_summary(metrics: &Value) -> Value {
    let rate = |key: &str| metrics[key].as_f64().filter(|v| (0.0..=1.0).contains(v));
    let prompts = |key: &str| {
        let items = metrics[key].as_array()?;
        if items.len() > 3 {
            return None;
        }
        items
            .iter()
            .map(|id| match id.as_str()? {
                name @ ("gateway" | "imports" | "csv") => Some(name),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    };
    json!({
        "examples":metrics["examples"].as_u64().filter(|n| *n > 0),
        "passed":metrics["passed"].as_bool(),
        "repetition_rate":rate("repetition_rate"),
        "reference_repetition_rate":rate("reference_repetition_rate"),
        "duplicate_block_rate":rate("duplicate_block_rate"),
        "reference_duplicate_block_rate":rate("reference_duplicate_block_rate"),
        "completion_rate":rate("completion_rate"),
        "reference_completion_rate":rate("reference_completion_rate"),
        "new_loops":prompts("new_loops"),
        "new_capped_copies":prompts("new_capped_copies"),
        "invalid_answers":prompts("invalid_answers"),
    })
}

fn feedback(report: &Value, tiers: &[String]) -> Value {
    // A confirmation outcome must be indistinguishable from finishing the
    // development phase alone. Keep interrupted studies distinct.
    let state = match report["status"].as_str() {
        Some("development_only" | "passed" | "incomplete") => "completed",
        Some("budget_exhausted") => "budget_exhausted",
        _ => "failed",
    };
    let mut samples = Vec::new();
    for trial in report["trials"].as_array().into_iter().flatten() {
        let (Some(number), Some(tier), Some(status)) = (
            trial["number"].as_u64(),
            trial["tier"].as_str(),
            trial["status"].as_str(),
        ) else {
            continue;
        };
        if !tiers.iter().any(|t| t == tier)
            || !matches!(
                status,
                "development_only" | "no_qualified_model" | "failed" | "budget_exhausted"
            )
        {
            continue;
        }
        let mut widths = json!({});
        for (width, count) in trial["widths"].as_object().into_iter().flatten() {
            if (width == "ternary" || matches!(width.as_bytes(), [b'1'..=b'8'])) && count.is_u64() {
                widths[width] = count.clone();
            }
        }
        let mut sample = json!({
            "number":number, "tier":tier, "status":status, "widths":widths,
            "bytes":trial["bytes"].as_u64(), "selection_increase":trial["increase"].as_f64(),
            "passes_selection":trial["passes_selection"].as_bool(),
            "within_budget":trial["within_budget"].as_bool()
        });
        if let Some(metrics) = trial.get("repetition") {
            let coding = repetition_summary(metrics);
            if coding["passed"] != true {
                sample["passes_selection"] = Value::Bool(false);
            }
            sample["repetition"] = coding;
        }
        samples.push(sample);
    }
    let frontier: Vec<_> = report["frontier"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_u64)
        .filter(|&n| samples.iter().any(|sample| sample["number"] == n))
        .collect();
    json!({"state":state,"development":samples,"frontier":frontier})
}
impl Assignment {
    pub fn review_study(&mut self) {
        if !self.assistant.review.active() {
            self.planning = false;
        }
    }

    pub fn can_plan(&self) -> bool {
        self.client.is_none()
            && !self.assistant.review.active()
            && self.task.as_ref().is_none_or(|task| task.finished)
    }

    pub fn prepare_url(&mut self) {
        if self.can_plan() {
            self.planning = true;
            self.review_error = None;
            self.assistant.focus_url();
        }
    }

    pub fn prepare_recipe(&mut self, index: usize) {
        if self.can_plan() {
            self.planning = true;
            self.review_error = None;
            self.assistant.select(index);
        }
    }

    pub fn take_open_optimise(&mut self) -> bool {
        std::mem::take(&mut self.open_optimise)
    }

    fn start(&mut self, run: &Run, planner: &Planner) -> Result<(), String> {
        let provider = self
            .providers
            .get(self.selected)
            .ok_or("Choose an agent.")?;
        let command = executable(provider, &self.program)?;
        let root = crate::root();
        let summary = Summary::check(run, planner, &root);
        if let Some(issue) = &summary.issue {
            return Err(issue.clone());
        }
        if self.brief.trim().is_empty() {
            return Err("Enter a goal for the agent.".into());
        }
        let run = planner.assignment(run, &root)?;
        let recipe: Value =
            serde_json::from_reader(fs::File::open(&run.recipe).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let scope = scope(&run, &recipe["settings"])?;
        let id = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let dir = root.join("runs/assignments").join(format!("task-{id}"));
        let session = dir.join("workspace");
        fs::create_dir_all(&session).map_err(|e| e.to_string())?;
        fs::write(dir.join("scope.json"), scope.to_string()).map_err(|e| e.to_string())?;
        snapshot(&dir, &json!({"state":"assigned"})).map_err(|e| e.to_string())?;
        let tools = json!({"name":"rotquant","command":"uv","args":["run","--no-project","--with","mcp==2.3.0","python",
            root.join("rotquant/assignment.py"),dir],"env":[]});
        let prompt = format!(
            "You are operating one RotQuant compression study. {}\nStudy scope\n{}\n\
            File and VRAM caps use bytes. Null means uncapped. Compute budget is total seconds. \
            Perplexity increases are fractions (0.02 means 2%). Use only the rotquant MCP tools. \
            Call start_study once, optionally narrowing tiers. Poll study_status(wait_seconds=30) \
            while assigned or running. Report any interruption. Detached means remote results are unknown. \
            Only compare trials with development_only status, measured bytes, passes_selection and \
            within_budget both true, and selection_increase strictly below max_ppl_increase. \
            Report coding loops against the reference when repetition is present. Missing metrics \
            mean unmeasured. A failed coding check excludes the trial even if perplexity improves. \
            The frontier can include ineligible trials. For smallest, minimise bytes. For quality, \
            minimise selection_increase. Report measured development results and propose a next \
            experiment. Never claim release quality. If tools are unavailable, report that fact. \
            Do not use the shell, change files, or create a GPU runtime.",
            self.brief.trim(),
            scope
        );
        self.client = Some(acp::start(
            &command,
            provider.args.clone(),
            &session,
            vec![tools],
            prompt,
            run.tiers.clone(),
        )?);
        self.task = Some(Task {
            dir,
            run,
            summary,
            started: false,
            finished: false,
        });
        self.approval = None;
        self.transcript.clear();
        self.message = format!("Connecting to {}", provider.name);
        Ok(())
    }
    pub fn tick(&mut self, ctx: &Context, engine: &mut Engine) -> bool {
        self.assistant.tick(ctx);
        if let Some(client) = &mut self.client {
            ctx.request_repaint_after(Duration::from_millis(150));
            let mut done = false;
            for event in client.poll() {
                match event {
                    acp::Event::Log(line) => self.message = line,
                    acp::Event::Text(t) => {
                        if self.transcript.len() < 256 * 1024 {
                            self.transcript.push_str(&t)
                        }
                    }
                    acp::Event::Permission {
                        title,
                        details,
                        options,
                    } => {
                        self.approval = Some(Request {
                            title,
                            details,
                            options,
                        })
                    }
                    acp::Event::Finished(ok, msg) => {
                        self.message = if ok {
                            msg
                        } else {
                            format!("Agent stopped. {msg}")
                        };
                        done = true;
                    }
                }
            }
            if done {
                self.client = None;
                self.approval = None
            }
        }
        if let Some(task) = &mut self.task
            && !task.started
            && !task.finished
        {
            let path = task.dir.join("requested.json");
            if path.exists() {
                let result = (|| {
                    let m = path.symlink_metadata().map_err(|e| e.to_string())?;
                    if !m.is_file() || m.len() > 1024 {
                        return Err("Invalid agent request".to_owned());
                    }
                    let data = fs::read(path).map_err(|e| e.to_string())?;
                    let req: Value = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
                    let run = validate(&task.run, &req)?;
                    engine.start_study(&run)?;
                    // The active summary reads its tiers from this frozen Run.
                    task.run = run;
                    Ok(())
                })();
                if let Err(e) = result {
                    self.message = e;
                    task.finished = true;
                    let _ = snapshot(&task.dir, &json!({"state":"failed"}));
                } else {
                    task.started = true;
                    let _ = snapshot(
                        &task.dir,
                        &json!({"state":"running","tiers":task.run.tiers}),
                    );
                    self.message = "Assigned study running".into();
                    return true;
                }
            } else if self.client.is_none() {
                task.finished = true;
                self.message.push_str(" No study was submitted.");
            }
        }
        false
    }
    pub fn complete(&mut self, report: Option<&Value>) {
        self.finish(|run| {
            report
                .map(|r| feedback(r, &run.tiers))
                .unwrap_or_else(|| json!({"state":"failed"}))
        });
    }
    pub fn detached(&mut self) {
        self.finish(|_| json!({"state":"detached"}));
    }
    pub fn cancelled(&mut self) {
        self.finish(|_| json!({"state":"cancelled"}));
    }
    fn finish(&mut self, state: impl FnOnce(&Run) -> Value) {
        if let Some(task) = self.task.as_mut().filter(|t| t.started && !t.finished) {
            task.finished = true;
            if let Err(e) = snapshot(&task.dir, &state(&task.run)) {
                self.message = e.to_string()
            }
        }
    }
    pub fn pending(&self) -> bool {
        self.approval.is_some()
    }
    fn provider_card(&mut self, ui: &mut Ui, recheck: &mut bool) -> bool {
        let mut connected = false;
        card(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 5.;
            ui.horizontal_wrapped(|ui| {
                ui.label(bold(
                    if self.planning {
                        "Choose a reviewer"
                    } else {
                        "2   Choose an agent"
                    },
                    17.,
                    WHITE,
                ));
                for (i, agent) in self.providers.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.selected, i, &agent.name)
                        .changed()
                    {
                        self.program.clear();
                    }
                }
                if ui.button("Refresh").clicked() {
                    self.providers = adapter::discover();
                    *recheck = true;
                }
            });
            if let Some(agent) = self.providers.get(self.selected) {
                let detected = executable(agent, &self.program);
                match &detected {
                    Ok(path) => {
                        connected = true;
                        ui.label(small(format!(
                            "Adapter detected. Sign in to {} on this computer before use.",
                            agent.name
                        )))
                        .on_hover_text(path.display().to_string());
                    }
                    Err(e) => {
                        ui.colored_label(ERROR, e);
                        if self.program.trim().is_empty() {
                            ui.collapsing(format!("How to set up {}", agent.name), |ui| {
                                ui.label(small(if agent.name == "Antigravity" {
                                    "Install the command line app, sign in, then choose Refresh."
                                } else {
                                    "Run this command in Terminal with npm installed, then choose Refresh."
                                }));
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(mono(&agent.install, WHITE));
                                    if ui.button("Copy").clicked() {
                                        ui.ctx().copy_text(agent.install.clone());
                                    }
                                });
                            });
                        }
                    }
                }
                ui.collapsing("Adapter settings (optional)", |ui| {
                    if let Ok(path) = detected {
                        ui.add(Label::new(mono(path.display().to_string(), MUTED)).wrap().selectable(true));
                    }
                    ui.label(small("To use another installation, choose its adapter executable. Leave blank for automatic detection."));
                    let example = match agent.name.as_str() {
                        "Codex" => "/opt/homebrew/bin/codex-acp",
                        "Antigravity" => "/usr/local/bin/agy",
                        _ => "/opt/homebrew/bin/claude-agent-acp",
                    };
                    field(ui, "Executable", &mut self.program, example, false);
                });
            } else {
                ui.colored_label(ERROR, "Refresh to find installed adapters.");
            }
        });
        connected
    }

    pub fn show(&mut self, ui: &mut Ui, run: &Run, planner: &Planner, engine: &Engine, c: Color32) {
        ui.add_enabled_ui(self.can_plan(), |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.planning, true, "Prepare a recipe");
                ui.selectable_value(&mut self.planning, false, "Assign a study");
            });
        });
        if self.planning {
            let Some(plan) = self.assistant.show(ui, c) else {
                self.review_error = None;
                return;
            };
            ui.collapsing("Ask another agent to review (optional)", |ui| {
                ui.label(small("Send the model plan and limits to your selected provider. Studio supplies no study tools. The reply is advice only."));
                ui.add_enabled_ui(!self.assistant.review.active(), |ui| {
                    let mut refreshed = false;
                    let connected = self.provider_card(ui, &mut refreshed);
                    if ui.add_enabled(connected, Button::new("Request review")).clicked()
                        && let Some(agent) = self.providers.get(self.selected) {
                        self.review_error = executable(agent,&self.program).and_then(|path|
                            self.assistant.review.start(&path,agent.args.clone(),&crate::root(),&plan)
                        ).err();
                    }
                    if let Some(error)=&self.review_error {ui.colored_label(ERROR,error);}
                });
            });
            self.assistant.review.show(ui);
            return;
        }
        ui.label(small(
            "The agent can start one study, choose from your tiers and review development results.",
        ));
        let busy = self.client.is_some() || engine.active(Kind::Job);
        if let Some(request) = &self.approval {
            let mut decision = None;
            card(ui, |ui| {
                ui.label(bold(&request.title, 17., c));
                ui.add(Label::new(&request.details).wrap().selectable(true));
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Deny").clicked() {
                        decision = Some(None)
                    }
                    for (id, label) in &request.options {
                        if ui.button(label).clicked() {
                            decision = Some(Some(id.clone()))
                        }
                    }
                });
            });
            if let Some(answer) = decision
                && let Some(client) = &mut self.client
            {
                client.decide(answer);
                self.approval = None
            }
        }
        if let Some(task) = self
            .task
            .as_ref()
            .filter(|t| self.client.is_some() || !t.finished)
        {
            card(ui, |ui| {
                ui.label(bold("Assigned study", 17., WHITE));
                task.summary.show(ui, &task.run);
                ui.label(small("Changes in Optimise apply to your next assignment. Stop a running study separately in Activity."));
            });
        } else {
            let key = review_key(run, planner);
            // Check the filesystem again on return from another page, even when
            // the user kept the same recipe path and changed its contents.
            let frame = ui.ctx().cumulative_frame_nr();
            if frame.saturating_sub(self.last_frame) > 1
                || self.preview.as_ref().is_none_or(|(k, _)| *k != key)
            {
                self.preview = Some((key, Summary::check(run, planner, &crate::root())));
            }
            self.last_frame = frame;
            let summary = &self.preview.as_ref().unwrap().1;
            let ready = summary.issue.is_none();
            let mut recheck = false;
            card(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 5.;
                ui.horizontal_wrapped(|ui| {
                    ui.label(bold("1   Review your study", 17., WHITE));
                    if ui.button("Open Optimise").clicked() {
                        self.open_optimise = true;
                    }
                    recheck = ui.button("Check again").clicked();
                });
                if ready {
                    if run.recipe.contains("/studio-examples/") {
                        ui.label(small("This is a synthetic CPU example. Assign study contacts the selected agent. Use Start study in Optimise for a fully offline run."));
                    } else {
                        ui.label(small("Review the inputs below. Choose a provider and check the goal before assigning."));
                    }
                } else {
                    ui.label(small("Set the model, text and compression levels in Optimise. Return here before starting the study."));
                }
                summary.show(ui, run);
            });
            ui.add_enabled_ui(!busy, |ui| {
                let connected = self.provider_card(ui, &mut recheck);
                card(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 5.;
                    ui.label(bold("3   Describe your goal",17.,WHITE));
                    ui.label(small("Write what you want the agent to compare or recommend. Set file size and quality limits in Optimise."));
                    ui.add(TextEdit::multiline(&mut self.brief)
                        .hint_text("Find the smallest tier below a 2% perplexity increase.")
                        .desired_rows(2).desired_width(f32::INFINITY));
                    ui.collapsing("What will the agent receive?", |ui| {
                        ui.label(small("Studio sends the goal, limits, tiers, rounds, where to run and development measurements. File paths, text and confirmation scores are excluded unless you put them in the goal. The provider’s permissions apply."));
                    });
                    let brief = !self.brief.trim().is_empty();
                    ui.horizontal_wrapped(|ui| {
                        for (ok,yes,no) in [
                            (ready, "Study configured", "Review Optimise"),
                            (connected,"Adapter found","Set up adapter"),
                            (brief,"Goal added","Enter a goal")
                        ] {
                            ui.label(small(if ok {yes} else {no}).color(if ok {MUTED} else {ERROR}));
                        }
                        if ui.add_enabled(ready && connected && brief,action("Assign study",c)).clicked() {
                            recheck=true;
                            if let Err(e)=self.start(run,planner) { self.message=e; }
                        }
                    });
                });
            });
            if recheck {
                self.preview = None;
            }
            if busy {
                ui.label(small(
                    "Wait for the current study to finish or stop it in Activity.",
                ));
            }
        }
        ui.horizontal_wrapped(|ui| {
            if let Some(client) = &mut self.client
                && ui.button("Cancel agent").clicked()
            {
                client.cancel();
                if let Some(t) = &mut self.task
                    && !t.started
                {
                    t.finished = true
                }
            }
            ui.label(small(&self.message));
        });
        if !self.transcript.is_empty() {
            card(ui, |ui| {
                ui.add(Label::new(&self.transcript).wrap().selectable(true));
            });
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_run_shows_next_steps_and_keeps_paths_out_of_the_main_view() {
        let root = std::env::temp_dir().join(format!(
            "rq-first-run-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(root.join("recipes")).unwrap();
        let run = Run {
            recipe: "recipes/local-dense.json".into(),
            tiers: vec!["RQ4".into()],
            rounds: 2,
            offline: true,
            ..Default::default()
        };
        fs::write(
            root.join(&run.recipe),
            include_str!("../../recipes/local-dense.json"),
        )
        .unwrap();
        let planner = Planner::default();
        let summary = Summary::check(&run, &planner, &root);
        assert!(summary.issue.is_some());
        assert_eq!(summary.model.path, Some(root.join("recipes/../model")));
        assert_eq!(
            summary.data.path,
            Some(root.join("recipes/../data/development.jsonl"))
        );
        let mut assignment = Assignment {
            providers: vec![adapter::Adapter {
                name: "Test agent".into(),
                path: Some(std::env::current_exe().unwrap()),
                args: vec![],
                install: String::new(),
            }],
            ..Default::default()
        };
        let context = Context::default();
        crate::style::configure(&context);
        let frame = context.run(Default::default(), |ctx| {
            CentralPanel::default().show(ctx, |ui| {
                summary.show(ui, &run);
                assert!(assignment.provider_card(ui, &mut false));
            });
        });
        let visible = frame
            .shapes
            .iter()
            .filter_map(|s| match &s.shape {
                Shape::Text(t) => Some(t.galley.text()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" ");
        for expected in [
            "Local decoder",
            "Choose a model folder",
            "Choose development text",
            "Adapter detected",
        ] {
            assert!(visible.contains(expected), "{visible}");
        }
        for hidden in [
            "local-dense.json",
            "/../",
            "development.jsonl",
            "target/debug",
        ] {
            assert!(!visible.contains(hidden), "{visible}");
        }
        fs::create_dir(root.join("model")).unwrap();
        for file in ["config.json", "tokenizer.json", "model.safetensors"] {
            fs::write(root.join("model").join(file), b"fixture").unwrap();
        }
        fs::create_dir(root.join("data")).unwrap();
        fs::write(root.join("data/development.jsonl"), b"{}").unwrap();
        let ready = Summary::check(&run, &planner, &root);
        assert!(ready.issue.is_none(), "{:?}", ready.issue);
        assert_eq!(ready.model.label, "model");
        assert_eq!(ready.data.label, "development.jsonl");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn preview_reuses_optimise_inputs_without_staging_or_assigning() {
        let root = std::env::temp_dir().join(format!(
            "rq-preview-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        fs::write(root.join("trial.json"), serde_json::to_vec(&json!({
            "format":"rotquant-recipe-v1", "model":"team/model",
            "settings":{"compute_budget":120, "max_ppl_increase":0.02, "max_bytes":2500000000_u64}
        })).unwrap()).unwrap();
        let mut run = Run {
            recipe: "trial.json".into(),
            tiers: vec!["RQ4".into()],
            rounds: 2,
            ..Default::default()
        };
        let planner = Planner::default();
        let summary = Summary::check(&run, &planner, &root);
        assert!(summary.issue.is_none(), "{:?}", summary.issue);
        assert_eq!(summary.model.label, "team/model");
        assert!(summary.data.label.contains("WikiText"));
        assert_eq!(
            summary.limits,
            "Smallest file   ·   2.5 GB limit   ·   Max +2% PPL   ·   2 min total"
        );
        let key = review_key(&run, &planner);
        run.offline = true;
        assert_ne!(key, review_key(&run, &planner));
        assert!(Summary::check(&run, &planner, &root).issue.is_some());
        run.colab.enabled = true;
        run.colab.new_gpu = Some("T4");
        assert!(
            Summary::check(&run, &planner, &root)
                .issue
                .unwrap()
                .contains("existing Colab")
        );
        run.colab.new_gpu = None;
        run.colab.session = "study".into();
        run.model = "other/model".into();
        let cloud = Summary::check(&run, &planner, &root);
        assert_eq!(cloud.model.label, "other/model");
        assert!(cloud.issue.is_none(), "{:?}", cloud.issue);
        run.confirm = true;
        assert!(Summary::check(&run, &planner, &root).issue.is_some());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn guided_assignment_renders_narrow_and_only_navigates_once() {
        let context = Context::default();
        crate::style::configure(&context);
        let planner = Planner::default();
        let mut a = Assignment {
            open_optimise: true,
            ..Default::default()
        };
        assert!(a.planning);
        a.review_study();
        assert!(!a.planning);
        assert!(a.take_open_optimise());
        assert!(!a.take_open_optimise());
        a.providers = vec![adapter::Adapter {
            name: "Codex".into(),
            path: None,
            args: vec![],
            install: "Install the adapter".into(),
        }];
        let provider = &a.providers[0];
        assert!(executable(provider, "").is_err());
        assert!(executable(provider, "./not-an-absolute-path").is_err());
        assert!(executable(provider, std::env::current_exe().unwrap().to_str().unwrap()).is_ok());
        let run = Run::default();
        let engine = Engine::new(crate::root());
        for frame in 0..3 {
            if frame == 2 {
                // Simulate stale readiness while away in Optimise. Returning
                // must refresh even if the visible form values have not changed.
                a.preview.as_mut().unwrap().1.issue = None;
                let _ = context.run(Default::default(), |_| {});
            }
            let _ = context.run(Default::default(), |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    ui.scope(|ui| {
                        ui.set_max_width(550.);
                        a.show(ui, &run, &planner, &engine, WHITE);
                        assert!(ui.min_rect().width() <= 551., "{:?}", ui.min_rect());
                    });
                });
            });
        }
        assert!(a.preview.as_ref().unwrap().1.issue.is_some());
        assert!(a.task.is_none() && a.client.is_none());
    }

    #[test]
    fn agent_cannot_replace_a_mounted_model_or_its_data() {
        let mut run = Run {
            tiers: vec!["RQ1".into(), "RQ4".into()],
            data: "development.jsonl".into(),
            ..Default::default()
        };
        run.colab.enabled = true;
        run.colab.session = "session".into();
        run.colab.volume = crate::engine::Volume::Drive;
        run.colab.volume_model = Some("original".into());
        let frozen = validate(&run, &json!({"tiers":["RQ4"], "volume_model":"other", "data":"secret", "model":"org/model", "upload_model":true})).unwrap();
        run.colab.volume_model = Some("new".into());
        assert_eq!(
            frozen.volume_model_path().unwrap(),
            Some(format!("{}/models/original", crate::engine::DRIVE))
        );
        let mounted = Input::model(&frozen, Path::new("/"), "");
        assert_eq!(mounted.label, "original");
        assert_eq!(
            mounted.path,
            frozen.volume_model_path().unwrap().map(PathBuf::from)
        );
        assert_eq!(frozen.data, "development.jsonl");
    }

    #[test]
    fn choices_only_narrow_the_scope() {
        let run = Run {
            tiers: vec!["RQ1".into(), "RQ4".into()],
            rounds: 2,
            ..Default::default()
        };
        for bad in [json!([]), json!(["RQ8"]), json!(["RQ1", "RQ1"])] {
            assert!(validate(&run, &json!({"tiers":bad})).is_err());
        }
        let got = validate(
            &run,
            &json!({"tiers":["RQ1"],"rounds":50,"model":"/tmp/foo"}),
        )
        .unwrap();
        assert_eq!(got.rounds, 2);
        assert_eq!(got.model, "");
        assert_eq!(got.tiers, ["RQ1"]);
    }
    #[test]
    fn scope_uses_recipe_defaults_and_rejects_opaque_fields() {
        let run = Run {
            model: "/private/model".into(),
            data: "secret.jsonl".into(),
            confirm: true,
            tiers: vec!["RQ3".into()],
            rounds: 1,
            ..Default::default()
        };
        let public = scope(&run, &json!({"prior_checkpoint":"/private/model"})).unwrap();
        assert_eq!(
            public,
            json!({
                "tiers":["RQ3"],"rounds":1,"backend":"Local","objective":"smallest",
                "max_bytes":null,"max_vram":null,"max_ppl_increase":0.02,"compute_budget":3600.
            })
        );
        for key in [
            "objective",
            "max_bytes",
            "max_vram",
            "max_ppl_increase",
            "compute_budget",
        ] {
            assert!(scope(&run, &json!({key:"/private/data"})).is_err());
        }
    }

    #[test]
    fn feedback_sends_only_paired_development_repetition_metrics() {
        let summary = json!({
            "examples":3, "passed":false, "repetition_rate":1./3.,
            "reference_repetition_rate":0., "completion_rate":2./3., "reference_completion_rate":1.,
            "duplicate_block_rate":1./3., "reference_duplicate_block_rate":0.,
            "new_loops":["imports"], "new_capped_copies":["gateway"], "invalid_answers":["csv"]
        });
        let mut report = json!({
            "status":"passed", "repetition":{"reload":"secret"},
            "confirmations":[{"repetition":{"passed":true,"prompt":"secret"}}],
            "trials":[{"number":0,"tier":"RQ3","status":"development_only",
                "passes_selection":true,"repetition":summary}]
        });
        report["trials"][0]["repetition"]["rows"] = json!([{"output_sha256":"secret"}]);
        let view = feedback(&report, &["RQ3".into()]);
        let sample = &view["development"][0];
        assert_eq!(sample["repetition"], summary);
        assert_eq!(sample["passes_selection"], false);
        assert!(!view.to_string().contains("secret"));

        // A new capped copy fails the gate even when the exact-loop rate is zero.
        report["trials"][0]["repetition"] = json!({
            "passed":false, "repetition_rate":0., "new_loops":[],
            "new_capped_copies":["imports"], "invalid_answers":[]
        });
        let view = feedback(&report, &["RQ3".into()]);
        let sample = &view["development"][0];
        assert_eq!(
            sample["repetition"]["new_capped_copies"],
            json!(["imports"])
        );
        assert_eq!(sample["passes_selection"], false);

        report["trials"][0]["repetition"] = json!({
            "passed":"secret", "new_loops":["gateway","secret"],
            "new_capped_copies":["csv","secret"],
            "invalid_answers":[{"prompt":"secret"}], "completion_rate":1.5,
            "reference_repetition_rate":-1, "repetition_rate":"secret"
        });
        let view = feedback(&report, &["RQ3".into()]);
        let sample = &view["development"][0];
        assert_eq!(sample["passes_selection"], false);
        assert!(
            sample["repetition"]
                .as_object()
                .unwrap()
                .values()
                .all(Value::is_null)
        );
        assert!(!view.to_string().contains("secret"));
    }

    #[test]
    fn feedback_exposes_development_gates_and_hides_confirmation_outcomes() {
        let tiers = ["RQ3".into()];
        let mut report = json!({
            "confirmations":["secret"], "finalists":["secret"], "frontier":[0,1,"secret"],
            "trials":[
                {"tier":"RQ3","status":"development_only","number":0,"bytes":12345,
                 "widths":{"3":4,"secret":1,"4":"secret"},"passes_selection":false,
                 "within_budget":true,"increase":0.027,"report":"secret","holdout":"secret"},
                {"tier":"RQ4","status":"development_only","number":1,"increase":0.001},
                {"tier":"RQ3","status":"passed","number":2,"increase":0.008}
            ]
        });
        let expected = json!({
            "state":"completed","frontier":[0],"development":[
                {"tier":"RQ3","status":"development_only","number":0,"bytes":12345,
                 "widths":{"3":4},"passes_selection":false,"within_budget":true,
                 "selection_increase":0.027}
            ]
        });
        for status in ["passed", "incomplete", "development_only"] {
            report["status"] = json!(status);
            assert_eq!(feedback(&report, &tiers), expected);
        }
        report["status"] = json!("budget_exhausted");
        let partial = feedback(&report, &tiers);
        assert_eq!(partial["state"], "budget_exhausted");
        assert_eq!(partial["development"], expected["development"]);
        report["status"] = json!("unknown");
        assert_eq!(feedback(&report, &tiers)["state"], "failed");
    }

    #[test]
    fn detaching_or_stopping_is_terminal_even_after_late_finish_events() {
        let dir = std::env::temp_dir().join(format!(
            "rq-finish-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let mut assignment = Assignment::default();
        for expected in ["detached", "cancelled", "failed"] {
            let mut run = Run::default();
            run.colab.enabled = expected == "detached";
            assignment.task = Some(Task {
                dir: dir.clone(),
                summary: Summary::check(&run, &Planner::default(), &dir),
                run,
                started: true,
                finished: false,
            });
            match expected {
                "detached" => assignment.detached(),
                "cancelled" => assignment.cancelled(),
                _ => assignment.complete(None),
            }
            assignment.complete(None);
            assignment.complete(Some(&json!({"status":"development_only"})));
            let state: Value =
                serde_json::from_slice(&fs::read(dir.join("state.json")).unwrap()).unwrap();
            assert_eq!(state, json!({"state":expected}));
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

#[cfg(all(test, unix))]
#[path = "assignment_e2e.rs"]
mod e2e;
