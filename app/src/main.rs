//! RotQuant desktop. The SDK owns every experiment and the pinned server owns inference.
mod acp;
mod adapter;
mod assignment;
mod brand;
mod chat;
mod engine;
mod hardware;
mod history;
#[cfg(target_os = "macos")]
mod icon;
mod planning;
mod results;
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

const TABS: [(&str, &str); 8] = [
    ("Optimise", "Compression study"),
    ("Results", "Experiment results"),
    ("Serve", "Local inference"),
    ("Activity", "Activity log"),
    ("Appearance", "Appearance"),
    ("System", "System and engine"),
    ("History", "Run history"),
    ("Agents", "Assign to an agent"),
];

struct Studio {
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
    release: &'static str,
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
            storage: Default::default(),
            history: Default::default(),
            agent: Default::default(),
            brand: Brand::default(),
            capacity: Default::default(),
            planner: Default::default(),
            chat: Default::default(),
            tab: 0,
            run,
            engine: Engine::new(root()),
            release: "12gb",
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
            match event {
                Event::Log(kind, line) => self.log(format!("{kind:?}   {line}")),
                Event::Ready(url) => {
                    self.log(format!("Serving at {url}"));
                    self.address = Some(url);
                }
                Event::Result(data) => {
                    self.agent.complete(Some(&data));
                    self.report = Some(data);
                    if self.tab == 0 || self.tab == 3 {
                        self.tab = 1
                    }
                }
                Event::Usage(data) => self.chat.record(self.release, &data),
                Event::Storage(value) => self.storage.record(value),
                Event::Delta(t) => {
                    if let Some(m) = self
                        .messages
                        .last_mut()
                        .filter(|x| x["role"] == "assistant")
                        && let Value::String(s) = &mut m["content"]
                    {
                        s.push_str(&t)
                    }
                }
                Event::Finished(kind, ok, s) => {
                    if kind == Kind::Storage {
                        self.storage.finish(ok, &s);
                    }
                    if kind == Kind::Job {
                        self.agent.complete(None);
                    }
                    if kind == Kind::Server {
                        self.address = None
                    }
                    if kind == Kind::Chat
                        && self.messages.last().is_some_and(|m| m["content"] == "")
                    {
                        self.messages.pop();
                    }
                    if !ok && s != "Stopped" && kind != Kind::Storage {
                        self.error = Some(s.clone())
                    }
                    self.log(format!("{kind:?}   {s}"));
                }
            }
        }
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
        if self.engine.active(Kind::Server)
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
        ui.add_space(8.);
        ui.horizontal(|ui| {
            if self.brand.mark(ui, self.brand.current, 43.).clicked() {
                self.tab = 4
            }
            ui.label(bold("RotQuant", 24., WHITE));
        });
        ui.add_space(14.);
        ui.label(mono(" WORKSPACE", MUTED));
        for i in [0, 7, 1, 6, 2, 3, 5, 4] {
            let name = TABS[i].0;
            if i == 3 {
                ui.separator();
            }
            if nav(ui, i, name, i == self.tab, c) {
                self.tab = i
            }
        }
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            if ui.ctx().content_rect().height() > 735. {
                self.capacity.summary(ui);
            }
            ui.label(mono(
                format!("ROTQUANT   /   v{}", env!("CARGO_PKG_VERSION")),
                MUTED,
            ));
            ui.add_space(4.);
            ui.separator();
            for (kind, status) in [
                (
                    Kind::Server,
                    if self.engine.ready() {
                        "Server ready"
                    } else if self.engine.active(Kind::Server) {
                        "Starting server"
                    } else {
                        "Server offline"
                    },
                ),
                (
                    Kind::Job,
                    if self.engine.active(Kind::Job) {
                        "Study active"
                    } else {
                        "Optimiser idle"
                    },
                ),
            ] {
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(vec2(13., 13.), Sense::hover());
                    ui.painter().circle_filled(
                        r.center(),
                        4.,
                        if self.engine.active(kind) {
                            c
                        } else {
                            Color32::from_gray(98)
                        },
                    );
                    ui.label(small(status));
                });
            }
        });
    }
    fn page(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(bold(TABS[self.tab].1, 30., WHITE));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.tab == 0 && ui.button("Assign to agent").clicked() {
                    self.tab = 7
                }
                if self.tab == 1 && ui.button("Open report").clicked() {
                    self.load_report()
                }
                if self.tab == 3 && ui.button("Copy log").clicked() {
                    ui.ctx()
                        .copy_text(self.activity.iter().cloned().collect::<Vec<_>>().join("\n"));
                }
            });
        });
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
        ScrollArea::vertical().id_salt(("page",self.tab)).auto_shrink([false,false]).show(ui,|ui|{
            match self.tab{
                0=>self.optimise(ui),
                1=>if self.engine.active(Kind::Job) && self.report.is_none() {
                    card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label(bold("Run in progress", 18., WHITE));
                        });
                        if let Some(s) = self.activity.back() {ui.label(mono(s, MUTED));}
                        if ui.button("View activity").clicked() { self.tab=3 }
                    });
                } else if let Some(r)=&self.report{
                    if r["colab"]["volume_synced"] == false {
                        ui.colored_label(ERROR, "Archive sync failed. Your verified local download is safe. Check the volume before disconnecting.");
                    } else if r["colab"]["volume_synced"] == true {
                        ui.colored_label(self.brand.accent(), "Archive verified on the mounted volume.");
                    }
                    if r["plan"]["per_bit"].is_object(){planning::plan(ui,r,self.brand.accent())}else{results::show(ui,r,self.brand.accent());}
                }else{
                    card(ui,|ui|{
                        ui.label(bold("No study selected",18.,WHITE));
                        ui.label(small("Open a saved study.json or start a new study to compare size and perplexity."));
                        if ui.add(action("New study",self.brand.accent())).clicked(){self.tab=0}
                    });
                },
                2=>self.serve(ui),
                3=>self.logs(ui),
                4=>self.brand.show(ui),
                5=>{
                    self.capacity.system(ui);
                    self.engine.machine_settings(ui);
                },
                6=>if let Some(choice)=self.history.show(ui,&root(),&self.run,self.brand.accent()){
                    match choice{
                        history::Choice::Report(report)=>{self.report=Some(report); self.error=None;self.tab=1},
                        history::Choice::Reconnect(receipt)=>match self.engine.reconnect(&receipt,false){
                            Ok(())=>{self.report=None;self.error=None;self.running_plan=false;self.tab=3;},
                            Err(e)=>self.error=Some(e)
                        }
                    }
                },
                _=> self.agent.show(ui,&self.run,&self.planner,&self.engine,self.brand.accent())
            }
            ui.add_space(10.);
        });
    }
}
impl eframe::App for Studio {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.handle(ctx);
        SidePanel::left("workspace")
            .exact_width(209.)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(10, 11, 12))
                    .inner_margin(Margin::symmetric(15, 23)),
            )
            .show(ctx, |ui| self.sidebar(ui));
        CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BASE)
                    .inner_margin(Margin::symmetric(33, 25)),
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
