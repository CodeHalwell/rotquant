//! RotQuant desktop. The SDK owns every experiment and the pinned server owns inference.
mod acp;
mod adapter;
mod answer;
mod assignment;
mod brand;
mod chat;
mod chat_retry;
mod compare;
mod desk;
mod development;
mod engine;
mod example;
mod fidelity;
mod gguf;
mod glimmer;
mod hardware;
mod history;
mod hub_lookup;
#[cfg(target_os = "macos")]
mod icon;
mod library;
mod models;
mod planning;
mod recipe_agent;
mod recipe_review;
mod results;
mod sources;
mod storage;
mod style;
mod telemetry;
mod workspace;

use brand::Brand;
use eframe::egui::{self, *};
use engine::{Engine, Event, Kind, Run};
use serde_json::Value;
use std::{collections::VecDeque, path::PathBuf, time::Duration};
use style::*;

fn append_reply(messages: &mut [Value], field: &str, chunk: &str) {
    if let Some(m) = messages.last_mut().filter(|m| m["role"] == "assistant") {
        if m[field].is_null() {
            m[field] = Value::String(String::new());
        }
        if let Value::String(text) = &mut m[field] {
            text.push_str(chunk);
        }
    }
}

fn finish_reply(messages: &mut Vec<Value>, repeated: bool) {
    let Some(m) = messages.last_mut().filter(|m| m["role"] == "assistant") else {
        return;
    };
    if repeated {
        m["_loop"] = Value::Bool(true);
    } else if m["content"] == "" && m["_thinking"].as_str().is_none_or(str::is_empty) {
        messages.pop();
    }
}

const TABS: [(&str, &str); 11] = [
    ("Optimise", "Compression study"),
    ("Results", "Experiment results"),
    ("Chat", "Chat"),
    ("Activity", "Activity log"),
    ("Appearance", "Appearance"),
    ("System", "System and engine"),
    ("History", "Run history"),
    ("Agents", "Agents"),
    ("Compare", "Compare models"),
    ("Quality", "Model quality"),
    ("Models", "Models"),
];

struct Studio {
    development: development::Development,
    example: example::Example,
    models: models::Models,
    fidelity: fidelity::Fidelity,
    comparison: compare::Comparison,
    desk: desk::Desk,
    storage: storage::Storage,
    history: history::History,
    agent: assignment::Assignment,
    brand: Brand,
    capacity: hardware::Capacity,
    planner: planning::Planner,
    chat: chat::Settings,
    tab: usize,
    run: Run,
    engine: Engine,
    release: String,
    address: Option<String>,
    draft: String,
    messages: Vec<Value>,
    report: Option<Value>,
    activity: VecDeque<String>,
    error: Option<String>,
    running_plan: bool,
}

fn root() -> PathBuf {
    if let Some(p) = std::env::var_os("ROTQUANT_ROOT") {
        return PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(path) = exe
            .ancestors()
            .find(|d| d.join("recipes/local-dense.json").is_file() && d.join("run.sh").is_file())
    {
        return path.to_path_buf();
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_owned()
}
impl Studio {
    fn new(ctx: &Context) -> Self {
        configure(ctx);
        let run = Run {
            recipe: "recipes/local-dense.json".into(),
            tiers: vec!["RQ3".into(), "RQ4".into(), "RQ5".into()],
            rounds: 3,
            offline: true,
            ..Default::default()
        };
        Self {
            development: Default::default(),
            example: Default::default(),
            models: Default::default(),
            fidelity: Default::default(),
            comparison: Default::default(),
            desk: Default::default(),
            storage: Default::default(),
            history: Default::default(),
            agent: Default::default(),
            brand: Brand::default(),
            capacity: Default::default(),
            planner: Default::default(),
            chat: Default::default(),
            tab: 2,
            run,
            engine: Engine::new(root()),
            release: "12gb".into(),
            address: None,
            draft: String::new(),
            messages: vec![],
            report: None,
            activity: VecDeque::new(),
            error: None,
            running_plan: false,
        }
    }
    fn log(&mut self, s: String) {
        if self.activity.len() == 500 {
            self.activity.pop_front();
        }
        self.activity.push_back(s)
    }
    fn handle(&mut self, ctx: &Context) {
        for event in self.engine.poll() {
            if self.comparison.active() && self.comparison.process(&event) {
                continue;
            }
            match event {
                Event::Log(kind, line) => {
                    if kind == Kind::Server {
                        self.capacity.server_log(&line);
                        if self.release == glimmer::ID
                            && let Some(stage) = glimmer::Setup::parse(&line)
                        {
                            self.desk.setup = Some(stage);
                        }
                    }
                    self.log(format!("{kind:?}   {line}"));
                }
                Event::Ready(url) => {
                    self.desk.setup = None;
                    self.capacity.ready();
                    self.log(format!("Serving at {url}"));
                    self.address = Some(url);
                    if self.desk.queued {
                        self.submit_chat(false);
                    }
                }
                Event::Result(data) if self.example.preparing => {
                    self.example.result = Some(data);
                }
                Event::Result(data) => {
                    self.agent.complete(Some(&data));
                    self.report = Some(data);
                    if self.tab == 0 || self.tab == 3 {
                        self.tab = 1
                    }
                }
                Event::Usage(data) => self.chat.record(&self.release, &data),
                Event::Storage(value) => self.storage.record(value),
                Event::Reasoning(t) => append_reply(&mut self.messages, "_thinking", &t),
                Event::Delta(t) => append_reply(&mut self.messages, "content", &t),
                Event::Finished(kind, ok, mut s) => {
                    if kind == Kind::Job && self.example.preparing {
                        self.finish_example(ok, s);
                        continue;
                    }
                    if kind == Kind::Storage {
                        self.storage.finish(ok, &s);
                    }
                    if kind == Kind::Job {
                        if ok && s.starts_with("Detached from Colab") {
                            self.agent.detached();
                        } else if s == "Stopped" {
                            self.agent.cancelled();
                        } else {
                            self.agent.complete(None);
                        }
                    }
                    if kind == Kind::Server {
                        if let Some(stage) = self.desk.setup.take()
                            && !ok
                            && s != "Stopped"
                        {
                            s = format!("{} ({s})", stage.failure());
                        }
                        self.desk.queued = false;
                        self.capacity.stopped();
                        self.address = None
                    }
                    if kind == Kind::Chat && !self.comparison.active() {
                        finish_reply(&mut self.messages, !ok && s == engine::REPETITION_STOP);
                    }
                    if !ok && s != "Stopped" && kind != Kind::Storage {
                        self.error = Some(s.clone())
                    }
                    self.log(format!("{kind:?}   {s}"));
                }
            }
        }
        self.comparison
            .tick(&mut self.engine, &mut self.capacity, &self.models.library);
        let pending = self.agent.pending();
        if self.agent.tick(ctx, &mut self.engine) {
            self.report = None;
            self.error = None;
            self.running_plan = false;
            self.log("Agent started the assigned study".into());
        }
        if !pending && self.agent.pending() {
            self.tab = 7
        }
        if self.comparison.active()
            || self.engine.active(Kind::Server)
            || self.engine.active(Kind::Job)
            || self.engine.active(Kind::Chat)
            || self.engine.active(Kind::Storage)
            || self.engine.active(Kind::Mount)
        {
            ctx.request_repaint_after(Duration::from_millis(if self.engine.active(Kind::Chat) {
                32
            } else {
                180
            }));
        }
    }
    fn sidebar(&mut self, ui: &mut Ui) {
        let c = self.brand.accent();
        ui.spacing_mut().item_spacing.y = 3.;
        ui.horizontal(|ui| {
            ui.add_space(5.);
            if self.brand.mark(ui, self.brand.current, 29.).clicked() {
                self.tab = 4
            }
            ui.label(bold("RotQuant", 20., WHITE));
        });
        ui.add_space(14.);
        for i in [2, 10, 8, 0, 7, 1, 9, 6, 3, 5, 4] {
            if i == 0 || i == 3 {
                ui.add_space(5.);
                ui.separator();
                ui.add_space(4.);
            }
            if nav(ui, i, TABS[i].0, i == self.tab, c) {
                self.tab = i
            }
        }
        let space = ui.available_height() - 106.;
        self.recents(ui, space);
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            if ui.available_height() > 91. {
                self.capacity.summary(ui);
            }
            ui.separator();
            ui.horizontal(|ui| {
                let active = self.engine.active(Kind::Server) || self.engine.active(Kind::Job);
                let (r, _) = ui.allocate_exact_size(vec2(12., 12.), Sense::hover());
                ui.painter()
                    .circle_filled(r.center(), 3.5, if active { c } else { MUTED });
                let status = if self.comparison.active() {
                    "Comparing models"
                } else if self.example.preparing {
                    "Preparing sample"
                } else if self.engine.active(Kind::Job) && self.running_plan {
                    "Inspecting model"
                } else if self.engine.active(Kind::Job) {
                    "Study running"
                } else if self.engine.ready() {
                    "Server ready"
                } else if active {
                    "Loading model"
                } else {
                    "Local workspace"
                };
                ui.label(small(status));
            });
        });
    }
    fn page(&mut self, ui: &mut Ui) {
        if self.tab != 2 {
            ui.horizontal(|ui| {
                ui.label(bold(TABS[self.tab].1, 24., WHITE));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if self.tab == 0
                        && self.run.recipe != "recipes/local-smoke.json"
                        && !self.engine.active(Kind::Job)
                        && ui
                            .button("Review in Agents")
                            .on_hover_text("Review this setup in Agents. Nothing starts yet.")
                            .clicked()
                    {
                        self.agent.review_study();
                        self.tab = 7
                    }
                    if self.tab == 1 && ui.button("Open report").clicked() {
                        self.load_report()
                    }
                    if self.tab == 3 && ui.button("Copy log").clicked() {
                        ui.ctx().copy_text(
                            self.activity.iter().cloned().collect::<Vec<_>>().join("\n"),
                        );
                    }
                });
            });
        }
        if let Some(message) = self.error.clone() {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(ERROR, message);
                if ui.small_button("Show log").clicked() {
                    self.tab = 3
                }
                if ui.small_button("Dismiss").clicked() {
                    self.error = None
                }
            });
        }
        ui.add_space(4.);
        if self.tab == 2 {
            self.serve(ui);
            return;
        }
        if self.tab == 0 {
            self.study_navigation(ui);
        }
        ScrollArea::vertical()
            .id_salt(("page", self.tab))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                self.page_content(ui);
                ui.add_space(10.);
            });
    }

    fn page_content(&mut self, ui: &mut Ui) {
        match self.tab {
            0 => self.optimise(ui),
            1 => self.study_results(ui),
            3 => self.logs(ui),
            4 => self.brand.show(ui),
            5 => {
                self.capacity.system(ui);
                self.engine.machine_settings(ui);
            }
            6 => self.run_history(ui),
            7 => {
                self.agent.show(
                    ui,
                    &self.run,
                    &self.planner,
                    &self.engine,
                    self.brand.accent(),
                );
                if self.agent.take_open_optimise() {
                    self.tab = 0;
                }
            }
            8 => self.comparison.show(
                ui,
                &mut self.engine,
                &mut self.capacity,
                self.brand.accent(),
                &self.models.library,
            ),
            9 => self.fidelity.show(ui, &root()),
            10 => self.models_page(ui),
            _ => unreachable!("Chat has its own layout"),
        }
    }

    fn study_results(&mut self, ui: &mut Ui) {
        let accent = self.brand.accent();
        let Some(report) = &self.report else {
            card(ui, |ui| {
                if self.engine.active(Kind::Job) {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(bold("Run in progress", 18., WHITE));
                    });
                    if let Some(s) = self.activity.back() {
                        ui.label(mono(s, MUTED));
                    }
                    if ui.button("View activity").clicked() {
                        self.tab = 3;
                    }
                } else {
                    ui.label(bold("No study selected", 18., WHITE));
                    ui.label(small("Open a saved study.json or start a new study to compare size and perplexity."));
                    if ui.add(action("New study", accent)).clicked() {
                        self.tab = 0;
                    }
                }
            });
            return;
        };
        if report["colab"]["volume_synced"] == false {
            ui.colored_label(ERROR, "Archive sync failed. Your verified local download is safe. Check the volume before disconnecting.");
        } else if report["colab"]["volume_synced"] == true {
            ui.colored_label(accent, "Archive verified on the mounted volume.");
        }
        if example::synthetic_report(report) {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Back to Optimise").clicked() {
                    self.tab = 0;
                }
                ui.label(small("Sample study on an untrained model. These scores only demonstrate the workflow."));
            });
        }
        if report["plan"]["per_bit"].is_object() {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Back to Optimise").clicked() {
                    self.tab = 0;
                }
                ui.label(small(if self.example.active() && self.running_plan {
                    "Inspection complete. Select Review to start the two sample trials."
                } else {
                    "Inspection only. Review the development text and precisions in Optimise before you start."
                }));
            });
            planning::plan(ui, report, accent);
        } else if report["status"] == "smoke_only" {
            card(ui, |ui| {
                ui.label(bold("CPU check complete", 18., WHITE));
                ui.label(small("The model ran on built-in text. To measure quality, return to Optimise, select Local decoder and add development text."));
                if ui.button("Back to Optimise").clicked() {
                    self.tab = 0;
                }
                ui.collapsing("Technical details", |ui| results::show(ui, report, accent));
            });
        } else {
            results::show(ui, report, accent);
        }
    }

    fn run_history(&mut self, ui: &mut Ui) {
        let busy = self.engine.active(Kind::Job)
            || self.engine.active(Kind::Storage)
            || self.engine.active(Kind::Mount);
        self.history.set_busy(busy);
        if let Some(choice) = self
            .history
            .show(ui, &root(), &self.run, self.brand.accent())
        {
            match choice {
                history::Choice::Duplicate(draft) => {
                    if busy {
                        self.error =
                            Some("Wait for the current job or storage operation to finish.".into());
                    } else {
                        self.example = Default::default();
                        self.run = *draft;
                        self.planner = Default::default();
                        self.storage = Default::default();
                        self.report = None;
                        self.running_plan = false;
                        self.error = None;
                        self.tab = 0;
                    }
                }
                history::Choice::Report(report) => {
                    self.report = Some(report);
                    self.error = None;
                    self.tab = 1
                }
                history::Choice::Reconnect(receipt) => match self.engine.reconnect(&receipt, false)
                {
                    Ok(()) => {
                        self.report = None;
                        self.error = None;
                        self.running_plan = false;
                        self.tab = 3;
                    }
                    Err(e) => self.error = Some(e),
                },
            }
        }
    }
}
impl eframe::App for Studio {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.models.tick();
        self.capacity.poll(ctx);
        self.handle(ctx);
        SidePanel::left("workspace")
            .exact_width(218.)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_gray(29))
                    .inner_margin(Margin::symmetric(10, 17)),
            )
            .show(ctx, |ui| self.sidebar(ui));
        CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BASE)
                    .inner_margin(Margin::symmetric(26, 18)),
            )
            .show(ctx, |ui| self.page(ui));
    }
}
fn main() -> eframe::Result {
    let viewport = ViewportBuilder::default()
        .with_inner_size([1120., 774.])
        .with_min_inner_size([880., 596.]);
    #[cfg(target_os = "macos")]
    let viewport = viewport.with_icon(icon::dock());
    #[cfg(not(target_os = "macos"))]
    let viewport = viewport.with_icon(brand::icon());
    eframe::run_native(
        "RotQuant",
        eframe::NativeOptions {
            viewport,
            ..Default::default()
        },
        Box::new(|cc| Ok(Box::new(Studio::new(&cc.egui_ctx)))),
    )
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn partial_thoughts_survive_stops_without_becoming_answers() {
        let mut messages = vec![json!({"role":"user","content":"Hello"})];
        append_reply(&mut messages, "_thinking", "late");
        assert!(messages[0].get("_thinking").is_none());
        messages.push(json!({"role":"assistant","content":""}));
        append_reply(&mut messages, "_thinking", "Ab");
        append_reply(&mut messages, "_thinking", "c");
        finish_reply(&mut messages, false);
        assert_eq!(messages[1]["_thinking"], "Abc");
        assert_eq!(messages[1]["content"], "");
        append_reply(&mut messages, "content", "Hi");
        finish_reply(&mut messages, true);
        assert_eq!(messages[1]["content"], "Hi");
        assert_eq!(messages[1]["_loop"], true);
        messages.push(json!({"role":"assistant","content":""}));
        finish_reply(&mut messages, false);
        assert_eq!(messages.len(), 2);
    }
}
