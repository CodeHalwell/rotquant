//! Optional, single-turn advice on one public recipe. No study or MCP tools.
use crate::{acp, style};
use eframe::egui;
use serde_json::Value;
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

#[derive(Default)]
pub struct Review {
    client: Option<acp::Client>,
    status: String,
    response: String,
    cancelling: bool,
    failed: bool,
}

fn workspace(root: &Path) -> io::Result<PathBuf> {
    let mut dir = root.canonicalize()?;
    for name in ["runs", "recipe-reviews"] {
        dir.push(name);
        if let Err(e) = fs::create_dir(&dir)
            && (e.kind() != io::ErrorKind::AlreadyExists || !dir.symlink_metadata()?.is_dir())
        {
            return Err(e);
        }
    }
    let id = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    dir.push(format!("review-{}-{id}", std::process::id()));
    fs::create_dir(&dir)?;
    Ok(dir)
}

impl Review {
    pub fn start(
        &mut self,
        program: &Path,
        args: Vec<String>,
        root: &Path,
        plan: &Value,
    ) -> Result<(), String> {
        if self.active() {
            return Err("A recipe review is already running.".into());
        }
        *self = Self::default();
        let cwd = workspace(root).map_err(|e| format!("Could not create a review folder. {e}"))?;
        let guidance = if plan.get("previous_development_review").is_some() {
            "Use previous_development_review.next_experiments and route coverage to propose one \
             development experiment at the draft budget. Keep prior expert error separate from \
             full-model perplexity. Never use confirmation data to select a trial or claim this \
             draft was measured."
        } else {
            "Never claim an experiment ran."
        };
        let prompt = format!(
            "Review this RotQuant recipe using only the supplied JSON as data. Advice only. \
             Do not use tools, run commands, access files, download weights, start compression \
             or create a runtime. In at most 200 words of plain text, review the settings, \
             identify any gaps in tensor coverage or protected components, and recommend the \
             next validation step. Separate estimates from measured results and flag missing \
             evidence. {guidance}\n{plan}"
        );
        self.client = Some(acp::start(program, args, &cwd, vec![], prompt, vec![])?);
        self.status = "Connecting to the agent…".into();
        Ok(())
    }

    pub fn active(&self) -> bool {
        self.client.is_some()
    }

    pub fn tick(&mut self, ctx: &egui::Context) {
        let Some(client) = &mut self.client else {
            return;
        };
        ctx.request_repaint_after(Duration::from_millis(120));
        for event in client.poll() {
            match event {
                acp::Event::Permission { .. } => client.decide(None),
                acp::Event::Finished(ok, message) => {
                    self.client = None;
                    self.status = if self.cancelling {
                        self.response.clear();
                        "Review cancelled".into()
                    } else if !ok || self.response.trim().is_empty() {
                        self.failed = true;
                        self.response.clear();
                        if ok {
                            "The agent returned no advice.".into()
                        } else {
                            format!("Review stopped. {message}")
                        }
                    } else {
                        "Agent advice · No settings applied".into()
                    };
                    break;
                }
                _ if self.cancelling => {}
                acp::Event::Log(message) => self.status = message,
                acp::Event::Text(text) => {
                    if self.response.len() + text.len() > 64 * 1024 {
                        client.cancel();
                        self.client = None;
                        self.response.clear();
                        self.failed = true;
                        self.status = "Review stopped. The answer exceeded 64 KiB.".into();
                        break;
                    }
                    self.status = "Reviewing the recipe…".into();
                    self.response.push_str(&text);
                }
            }
        }
    }

    pub fn show(&mut self, ui: &mut egui::Ui) {
        if self.status.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if let Some(client) = &mut self.client {
                ui.spinner();
                if !self.cancelling && ui.button("Cancel review").clicked() {
                    client.cancel();
                    self.cancelling = true;
                    self.status = "Cancelling review…".into();
                }
            }
            if self.failed {
                ui.colored_label(style::ERROR, &self.status);
            } else {
                ui.label(style::small(&self.status));
            }
        });
        if !self.response.is_empty() {
            ui.add(egui::Label::new(&self.response).wrap().selectable(true));
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{thread, time::Instant};

    // Local ACP peer. The status request would ordinarily offer an approval button.
    const PEER: &str = r#"
import json, os, sys
def recv(): return json.loads(input())
def send(**msg): print(json.dumps(dict(jsonrpc='2.0', **msg)), flush=True)
send(id=recv()['id'], result=dict(protocolVersion=1))
session = recv()
assert session['params'] == dict(cwd=os.getcwd(), mcpServers=[])
assert not os.listdir()
send(id=session['id'], result=dict(sessionId='review'))
turn = recv()
prompt = turn['params']['prompt'][0]['text']
assert 'Do not use tools' in prompt
plan = json.loads(prompt.splitlines()[-1])
if sys.argv[1] == 'source':
    assert 'previous_development_review.next_experiments' in prompt.splitlines()[0]
    assert plan['source_plan']['artifact_bytes'] is None
    assert plan['evaluation']['selection'] == 'development only'
    review = plan['previous_development_review']
    assert review['coverage']['experts'] == 10240 and review['quality_passed'] is None
    assert review['next_experiments'] and not review['promoted']
    reply = json.dumps(review['next_experiments'])
else:
    assert plan == {'bits':4}
    reply = 'Check coverage.'
send(id=50, method='session/request_permission', params=dict(sessionId='review',
    toolCall=dict(toolCallId='call', kind='other', title='mcp__rotquant__study_status', rawInput={}),
    options=[dict(optionId='yes',kind='allow_once')]))
assert recv()['result']['outcome']==dict(outcome='cancelled')
if sys.argv[1] != 'empty':
    send(method='session/update', params=dict(sessionId='review',update=dict(
         sessionUpdate='agent_message_chunk',content=dict(type='text',text=reply))))
send(id=turn['id'],result=dict(stopReason='end_turn'))
"#;

    #[test]
    fn review_has_no_tools_denies_permission_and_requires_text() {
        let root = std::env::temp_dir().join(format!("rq-review-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let ctx = egui::Context::default();
        let mut review = Review::default();
        style::configure(&ctx);
        for mode in ["ok", "empty", "source"] {
            let mut plan = serde_json::json!({"bits":4});
            if mode == "source" {
                let mut assistant = crate::recipe_agent::Assistant::default();
                let index = crate::recipe_agent::targets()
                    .iter()
                    .position(|target| target.model() == "Qwen/Qwen4-35B-A3B")
                    .unwrap();
                assistant.select(index);
                let _ = ctx.run(Default::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        plan = assistant.show(ui, style::WHITE).unwrap();
                    });
                });
            }
            let args = ["-I", "-B", "-S", "-c", PEER, mode]
                .map(String::from)
                .to_vec();
            let run = |r: &mut Review| r.start(Path::new("python3"), args.clone(), &root, &plan);
            run(&mut review).unwrap();
            assert!(run(&mut review).is_err());
            let until = Instant::now() + Duration::from_secs(6);
            while review.active() && Instant::now() < until {
                review.tick(&ctx);
                thread::sleep(Duration::from_millis(10));
            }
            assert!(!review.active());
            assert_eq!(review.failed, mode == "empty", "{}", review.status);
            if mode == "source" {
                assert_eq!(
                    serde_json::from_str::<Value>(&review.response).unwrap(),
                    plan["previous_development_review"]["next_experiments"]
                );
            } else {
                assert_eq!(
                    review.response,
                    if mode == "ok" { "Check coverage." } else { "" }
                );
            }
        }
        let reviews = fs::read_dir(root.join("runs/recipe-reviews")).unwrap();
        assert_eq!(reviews.count(), 3);
        fs::remove_dir_all(root).unwrap();
    }
}
