//! One agent session may narrow the chosen tiers and start one frozen study.
//! It never supplies process arguments, local file paths, or confirmation data.
use crate::{
    acp, adapter,
    engine::{Engine, Kind, Run},
    planning::Planner,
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
    started: bool,
    finished: bool,
}
struct Request {
    title: String,
    details: String,
    options: Vec<(String, String)>,
}

pub struct Assignment {
    providers: Vec<adapter::Adapter>,
    selected: usize,
    program: String,
    brief: String,
    client: Option<acp::Client>,
    task: Option<Task>,
    approval: Option<Request>,
    transcript: String,
    message: String,
}

impl Default for Assignment {
    fn default() -> Self {
        Self{providers:adapter::discover(),selected:0,program:String::new(),
            brief:"Minimise checkpoint size and perplexity. Compare the development frontier and recommend the next experiment.".into(),
            client:None,task:None,approval:None,transcript:String::new(),message:String::new()}
    }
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
fn feedback(r: &Value) -> Value {
    let samples=r["trials"].as_array().into_iter().flatten().map(|trial|{
        json!({"tier":trial["tier"],"bytes":trial["bytes"],"selection_increase":trial["increase"],
            "number":trial["number"],"widths":trial["widths"]})
    }).collect::<Vec<_>>();
    json!({"state":"completed","development":samples,"frontier":r["frontier"]})
}
impl Assignment {
    fn start(&mut self, run: &Run, planner: &Planner) -> Result<(), String> {
        let provider = &self.providers[self.selected];
        let command = if self.program.trim().is_empty() {
            provider.path.clone()
        } else {
            Some(PathBuf::from(self.program.trim()))
        }
        .filter(|p| p.is_absolute() && p.is_file())
        .ok_or("Choose the installed ACP executable.")?;
        let root = crate::root();
        if run.tiers.is_empty() {
            return Err("Choose at least one tier first.".into());
        }
        if run.colab.enabled && (run.colab.new_gpu.is_some() || run.colab.session.trim().is_empty())
        {
            return Err(
                "For an agent assignment, select an existing Colab session in Optimise.".into(),
            );
        }
        if run.colab.enabled {
            run.colab.existing_session()?;
            run.colab.volume_path()?;
        }
        let run = planner.assignment(run, &root)?;
        let id = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let dir = root.join("runs/assignments").join(format!("task-{id}"));
        let session = dir.join("workspace");
        fs::create_dir_all(&session).map_err(|e| e.to_string())?;
        let scope = json!({"tiers":run.tiers,"rounds":run.rounds,"backend":if run.colab.enabled{"Colab"}else{"Local"}});
        fs::write(dir.join("scope.json"), scope.to_string()).map_err(|e| e.to_string())?;
        snapshot(&dir, &json!({"state":"assigned"})).map_err(|e| e.to_string())?;
        let tools = json!({"name":"rotquant","command":"uv","args":["run","--no-project","--with","mcp==2.3.0","python",
            root.join("rotquant/assignment.py"),dir],"env":[]});
        let prompt = format!(
            "You are operating one RotQuant compression study. {}\nScope: {}. Use only the rotquant MCP tools. Call start_study once to launch this study, optionally narrowing tiers. Use study_status(wait_seconds=30) until completion. Report measured development results and proposals. Never treat development metrics as holdout results. If these tools are unavailable, report that fact. Do not use the shell, change files, or create a GPU runtime.",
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
            started: false,
            finished: false,
        });
        self.approval = None;
        self.transcript.clear();
        self.message = format!("Connecting to {}", provider.name);
        Ok(())
    }
    pub fn tick(&mut self, ctx: &Context, engine: &mut Engine) -> bool {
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
                    engine.start_study(&run)
                })();
                if let Err(e) = result {
                    self.message = e;
                    task.finished = true;
                    let _ = snapshot(&task.dir, &json!({"state":"failed"}));
                } else {
                    task.started = true;
                    let _ = snapshot(&task.dir, &json!({"state":"running"}));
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
        if let Some(task) = self.task.as_mut().filter(|t| t.started && !t.finished) {
            let state = report
                .map(feedback)
                .unwrap_or_else(|| json!({"state":"failed"}));
            task.finished = true;
            if let Err(e) = snapshot(&task.dir, &state) {
                self.message = e.to_string()
            }
        }
    }
    pub fn pending(&self) -> bool {
        self.approval.is_some()
    }
    pub fn show(&mut self, ui: &mut Ui, run: &Run, planner: &Planner, engine: &Engine, c: Color32) {
        ui.label(small("Assign one configured study. The agent can choose a subset of tiers and review development results."));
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
        ui.add_enabled_ui(!busy,|ui|{
            card(ui,|ui|{
                ui.horizontal_wrapped(|ui|{
                    for (i,adapter) in self.providers.iter().enumerate(){
                        if ui.selectable_value(&mut self.selected,i,&adapter.name).clicked(){self.program.clear()}
                    }
                    if ui.button("Refresh").clicked(){self.providers=adapter::discover()}
                });
                if let Some(adapter)=self.providers.get(self.selected){
                    if let Some(p)=&adapter.path{ui.label(mono(p.display().to_string(),MUTED));}
                    else {ui.label(small(&adapter.install));}
                    ui.collapsing("Adapter executable",|ui|{field(ui,"Local program",&mut self.program,"Use detected executable",false);});
                }
                ui.label(bold("Assignment",16.,WHITE));
                ui.add(TextEdit::multiline(&mut self.brief).desired_rows(3).desired_width(f32::INFINITY));
                {
                // Once assigned, edits on Optimise apply only to future runs.
                let run = self.task.as_ref().filter(|t| self.client.is_some() || !t.finished)
                    .map_or(run, |t| &t.run);
                let backend=if run.colab.enabled{"Google Colab"}else{"Local"};
                ui.label(mono(format!("{backend}   /   {}   /   {} rounds per tier",run.tiers.join(" · "),run.rounds),c));
                match run.volume_model_path() {
                    Ok(Some(path)) => {
                        ui.add(Label::new(mono(format!("Mounted model  {path}"), WHITE)).wrap().selectable(true));
                        if let Err(e) = run.check_volume_model(true) { ui.colored_label(ERROR,e); }
                    }
                    Ok(None) => {
                        let target=if run.model.trim().is_empty(){run.recipe.trim()}else{run.model.trim()};
                        ui.add(Label::new(small(target)).wrap());
                    }
                    Err(e) => {ui.colored_label(ERROR,e);}
                }
                let mode=if run.confirm{"Fresh confirmation enabled"}else{"Development only"};
                ui.label(small(format!("{} · {mode}",planner.limits())));
                if run.colab.enabled {
                    ui.label(small(format!("Existing session  {} · {}",
                        run.colab.session.trim(), if run.colab.volume_model.is_some() {"Mounted model · offline"} else if run.colab.upload_model {"Model upload enabled"} else {"Hub model"})));
                    match run.colab.volume_path() {
                        Ok(Some(path)) => { ui.add(Label::new(small(format!("Archive  {path}"))).wrap()); }
                        Ok(None) => { ui.label(small("Runtime disk only")); }
                        Err(msg) => { ui.colored_label(ERROR,msg); }
                    }
                }
                }
                ui.label(small("Sends this brief, tier choices and development metrics to the selected agent. Its account and tool permissions apply. Stop the study separately in Activity."));
                if ui.add_enabled(!self.providers.is_empty()&&!self.brief.trim().is_empty(),action("Assign study",c)).clicked()
                    && let Err(e)=self.start(run,planner){self.message=e}
            });
        });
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
    fn no_confirmation_feedback() {
        let output = feedback(
            &json!({"confirmations":["secret"],"trials":[{"increase":0.02,"holdout":"secret"}]}),
        );
        assert!(!output.to_string().contains("secret"));
    }
}

#[cfg(all(test, unix))]
#[path = "assignment_e2e.rs"]
mod e2e;
