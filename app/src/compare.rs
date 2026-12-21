//! Compare two independent, sequential local servers with one frozen request.
use super::*;
use serde_json::json;

struct Pair([String; 2]);
impl Default for Pair {
    fn default() -> Self {
        Self(models::RELEASES.map(str::to_owned))
    }
}
impl Pair {
    fn sealed(&self) -> bool {
        self.0
            .iter()
            .all(|id| models::RELEASES.contains(&id.as_str()))
    }
    fn validate(
        &self,
        library: &library::Library,
        engine: &Engine,
        context: u32,
    ) -> Result<(), String> {
        if self.0[0] == self.0[1] {
            return Err("Choose two different models.".into());
        }
        for id in &self.0 {
            if models::RELEASES.contains(&id.as_str()) {
                if context < 1024 {
                    return Err(
                        "The Qwen4 hybrid needs a common context of at least 1,024 tokens.".into(),
                    );
                }
            } else if id != glimmer::ID && library.get(id).is_none() {
                return Err("Choose a model still in your library.".into());
            }
            engine.local_model(id)?;
        }
        Ok(())
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
enum Phase {
    #[default]
    Idle,
    Start,
    Loading,
    Send,
    Streaming,
    Release,
    Draining,
    Cancelled,
}

#[derive(Default)]
struct Reply {
    thinking: String,
    text: String,
    metrics: Option<Value>,
    complete: bool,
}

impl Reply {
    fn summary(&self) -> Option<String> {
        let value = self.metrics.as_ref()?;
        let t = &value["timings"];
        let speed = t["predicted_per_second"]
            .as_f64()
            .filter(|n| n.is_finite() && *n > 0.)
            .map(|r| format!("{r:.1} tok/s"))
            .unwrap_or_else(|| "Speed unavailable".into());
        let first = value["client"]["first_answer_ms"]
            .as_f64()
            .map(|t| format!("{t:.0} ms to answer"))
            .unwrap_or_else(|| "Latency unavailable".into());
        let hits = t["cache_n"]
            .as_u64()
            .or_else(|| value["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64())
            .map(|n| format!("{n} cached"))
            .unwrap_or_else(|| "Cache unknown".into());
        Some(format!("{speed}   ·   {first}   ·   {hits}"))
    }
}

#[derive(Default)]
pub struct Comparison {
    next: Pair,
    pair: Pair,
    draft: String,
    request: Value,
    phase: Phase,
    first: usize,
    turn: usize,
    repeat: bool,
    context: u32,
    replies: [Vec<Reply>; 2],
    error: Option<String>,
}

fn request(prompt: &str, context: u32) -> Value {
    json!({"messages":[{"role":"user","content":prompt.trim()}],
        "temperature":0.0,"seed":0,"top_p":1.0,"repeat_penalty":1.0,
        "max_tokens":context.min(1024),
        "chat_template_kwargs":{"enable_thinking":true},"reasoning_format":"auto",
        "reasoning_control":true,"reasoning_budget_tokens":512})
}

impl Comparison {
    pub fn active(&self) -> bool {
        self.phase != Phase::Idle
    }
    fn index(&self) -> usize {
        (self.first + self.turn) % 2
    }

    fn report(&self) -> Value {
        let mut outputs = Vec::new();
        for (i, model) in self.pair.0.iter().enumerate() {
            let turns: Vec<_> = self.replies[i]
                .iter()
                .enumerate()
                .map(|(j, reply)| {
                    json!({
                        "phase":if j==0 {"first request"} else {"repeat request"},
                        "complete":reply.complete,"answer":reply.text,"metrics":reply.metrics
                    })
                })
                .collect();
            outputs.push(json!({"model":model,"manifest_sha256":engine::release_digest(model).ok(),"turns":turns}));
        }
        json!({"format":"rotquant-studio-comparison-v1","first":self.pair.0[self.first],"context":self.context,
            "request":self.request,"outputs":outputs,"status":self.status(),"error":self.error})
    }

    fn fail(&mut self, reason: &str) {
        self.error = Some(reason.into());
        self.phase = Phase::Cancelled;
    }

    fn start(&mut self, context: u32) {
        self.pair = Pair(self.next.0.clone());
        self.context = context;
        self.request = request(&self.draft, context);
        if !self.pair.sealed() {
            chat::use_native_template(&mut self.request);
        }
        if self.status() == "Complete" {
            self.first = 1 - self.first;
        }
        self.replies = Default::default();
        self.turn = 0;
        self.error = None;
        self.phase = Phase::Start;
    }

    // Only consume the stream events we own. The common log and hardware
    // observers still receive server lifecycle and task completion events.
    pub fn process(&mut self, event: &Event) -> bool {
        let idx = self.index();
        match event {
            Event::Ready(_) if self.phase == Phase::Loading => self.phase = Phase::Send,
            Event::Delta(text) | Event::Reasoning(text) => {
                if self.phase == Phase::Streaming
                    && let Some(reply) = self.replies[idx].last_mut()
                {
                    if matches!(event, Event::Reasoning(_)) {
                        reply.thinking.push_str(text);
                    } else {
                        reply.text.push_str(text);
                    }
                }
                return true;
            }
            Event::Usage(value) => {
                if self.phase == Phase::Streaming
                    && let Some(reply) = self.replies[idx].last_mut()
                {
                    reply.metrics = Some(value.clone());
                }
                return true;
            }
            Event::Finished(Kind::Chat, ok, reason) if self.phase == Phase::Streaming => {
                let Some(reply) = self.replies[idx].last_mut() else {
                    self.fail("Missing comparison turn.");
                    return false;
                };
                if !ok || reply.text.trim().is_empty() || reason == "Stopped" {
                    self.fail(if !ok {
                        reason
                    } else {
                        "The reply did not finish."
                    });
                } else {
                    reply.complete = true;
                    self.phase = if self.repeat && self.replies[idx].len() == 1 {
                        Phase::Send
                    } else {
                        Phase::Release
                    };
                }
            }
            Event::Finished(Kind::Server, _, _)
                if !matches!(self.phase, Phase::Draining | Phase::Cancelled) =>
            {
                self.fail("Server stopped before the comparison finished.");
            }
            _ => (),
        }
        false
    }

    pub fn tick(
        &mut self,
        engine: &mut Engine,
        capacity: &mut hardware::Capacity,
        library: &library::Library,
    ) {
        let idx = self.index();
        match self.phase {
            Phase::Start => {
                let name = &self.pair.0[idx];
                match self
                    .pair
                    .validate(library, engine, self.context)
                    .and_then(|()| models::start(name, library, self.context, engine, capacity))
                {
                    Ok(()) => self.phase = Phase::Loading,
                    Err(error) => self.fail(&error),
                }
            }
            Phase::Send => match engine.chat(self.request.clone()) {
                Ok(()) => {
                    self.replies[idx].push(Reply::default());
                    self.phase = Phase::Streaming;
                }
                Err(error) => self.fail(&error),
            },
            Phase::Release => {
                engine.stop(Kind::Server);
                self.phase = Phase::Draining;
            }
            Phase::Cancelled if engine.active(Kind::Server) || engine.active(Kind::Chat) => {
                engine.stop(Kind::Server);
            }
            Phase::Cancelled => self.phase = Phase::Idle,
            Phase::Draining if !engine.active(Kind::Server) && !engine.active(Kind::Chat) => {
                if self.turn == 0 {
                    self.turn = 1;
                    self.phase = Phase::Start;
                } else {
                    self.phase = Phase::Idle;
                }
            }
            _ => (),
        }
    }

    fn status(&self) -> &'static str {
        match self.phase {
            Phase::Idle if self.error.is_some() => "Interrupted",
            Phase::Idle
                if self
                    .replies
                    .iter()
                    .all(|v| !v.is_empty() && v.iter().all(|r| r.complete)) =>
            {
                "Complete"
            }
            Phase::Idle => "Ready",
            Phase::Start | Phase::Loading => "Loading",
            Phase::Send | Phase::Streaming => "Generating",
            Phase::Release | Phase::Draining => "Unloading",
            Phase::Cancelled => "Stopping",
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        engine: &mut Engine,
        capacity: &mut hardware::Capacity,
        c: Color32,
        library: &library::Library,
    ) {
        let busy = self.active();
        let blocked = !busy && (engine.active(Kind::Chat) || engine.active(Kind::Server));
        ui.label(small(
            "One prompt, two independent runs. Models load one at a time on this Mac.",
        ));
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (i, slot) in self.next.0.iter_mut().enumerate() {
                    ui.push_id(("model-pair", i), |ui| {
                        if i == 1 {
                            ui.label(small("vs"));
                        }
                        if let Some(id) = models::picker(ui, slot, library, capacity) {
                            *slot = id;
                        }
                    });
                }
            });
        });
        let context = self
            .next
            .0
            .iter()
            .map(|id| models::context(id, library, capacity))
            .min()
            .unwrap();
        let settings = if self.next.sealed() {
            "Low reasoning"
        } else {
            "Model templates"
        };
        ui.horizontal_wrapped(|ui|{
            ui.label(small(format!("{settings}   ·   Seed 0   ·   Greedy   ·   {} context",
                if busy {self.context} else {context})));
            ui.add_enabled(!busy,Checkbox::new(&mut self.repeat,"Repeat with warm cache"))
                .on_hover_text("Send the same request twice per model with the server still loaded. The cache counter shows actual reuse.");
        });
        let columns = |ui: &mut Ui| {
            ui.columns(2, |cols| {
                for (i, col) in cols.iter_mut().enumerate() {
                    card(col, |ui| {
                        let current = busy && i == self.index();
                        ui.horizontal(|ui| {
                            let id = if self.request.is_null() {
                                &self.next.0[i]
                            } else {
                                &self.pair.0[i]
                            };
                            let name = models::title(id, library);
                            ui.add(Label::new(bold(&name, 16., WHITE)).truncate())
                                .on_hover_text(name);
                            if current {
                                ui.spinner();
                                ui.label(small(self.status()));
                            }
                        });
                        if !busy {
                            let (plan, color) = models::estimate(
                                if self.request.is_null() {
                                    &self.next.0[i]
                                } else {
                                    &self.pair.0[i]
                                },
                                library,
                                capacity,
                            );
                            ui.label(RichText::new(plan).size(13.).color(if color == WHITE {
                                MUTED
                            } else {
                                color
                            }));
                        }
                        let height = (ui.ctx().content_rect().height() - 450.).clamp(140., 670.);
                        ScrollArea::vertical()
                            .id_salt(("side", i))
                            .max_height(height)
                            .auto_shrink([false, false])
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                ui.set_min_height(height);
                                if self.replies[i].is_empty() && !current {
                                    ui.label(small("Awaiting a prompt"));
                                }
                                for (j, reply) in self.replies[i].iter().enumerate() {
                                    ui.push_id((i, j), |ui| {
                                        if j == 1 {
                                            ui.separator();
                                            ui.label(small("Repeated prompt"));
                                        }
                                        if !reply.thinking.is_empty() {
                                            crate::desk::thinking(
                                                ui,
                                                &reply.thinking,
                                                current && !reply.complete && reply.text.is_empty(),
                                            );
                                        }
                                        ui.add(
                                            Label::new(reply.text.as_str()).wrap().selectable(true),
                                        );
                                        if let Some(summary) = reply.summary() {
                                            ui.label(small(summary));
                                        }
                                        if reply.complete && ui.small_button("Copy reply").clicked()
                                        {
                                            ui.ctx().copy_text(reply.text.clone());
                                        }
                                        if !reply.complete && !current {
                                            ui.colored_label(ERROR, "Incomplete");
                                        }
                                    });
                                }
                            });
                    });
                }
            });
        };
        columns(ui);
        if blocked {
            ui.label(small(
                "Unload the model in Chat before starting a comparison.",
            ));
        }
        if let Some(e) = &self.error {
            ui.colored_label(ERROR, e);
        }
        if !self.request.is_null() {
            ui.horizontal_wrapped(|ui| {
                ui.label(small(format!(
                    "{}   ·   {} first",
                    self.status(),
                    models::title(&self.pair.0[self.first], library)
                )));
                if ui
                    .small_button("Copy comparison JSON")
                    .on_hover_text("Includes your prompt, replies and measured timings.")
                    .clicked()
                {
                    ui.ctx().copy_text(self.report().to_string());
                }
                if let Some(prompt) = self.request["messages"][0]["content"].as_str() {
                    ui.add(Label::new(small(prompt)).truncate())
                        .on_hover_text(prompt);
                }
            });
        }
        desk::compose_frame().show(ui, |ui| {
            let enter = desk::composer(ui, &mut self.draft, !busy, true, "Ask both models");
            ui.horizontal(|ui| {
                let enabled = !busy && !blocked && !self.draft.trim().is_empty();
                ui.label(small("Shared prompt"));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if busy {
                        if ui.button("Stop comparison").clicked() {
                            self.fail("Stopped. Existing replies have been kept.");
                        }
                    } else if (ui.add_enabled(enabled, action("Compare", c)).clicked() || enter)
                        && enabled
                    {
                        match self.next.validate(library, engine, context) {
                            Ok(()) => self.start(context),
                            Err(e) => self.error = Some(e),
                        }
                    }
                });
            });
        });
        if self.active() {
            ui.ctx().request_repaint_after(Duration::from_millis(90));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_shared_request_and_cancellation_preserve_the_first_reply() {
        let mut pair = Comparison {
            draft: " Original ".into(),
            ..Default::default()
        };
        pair.start(2048);
        assert_eq!(pair.request["messages"][0]["content"], "Original");
        pair.draft = "changed".into();
        pair.phase = Phase::Streaming;
        pair.replies[0].push(Reply::default());
        assert!(pair.process(&Event::Reasoning("model thoughts".into())));
        assert!(pair.process(&Event::Delta("answer".into())));
        assert_eq!(pair.replies[0][0].thinking, "model thoughts");
        assert!(!pair.report().to_string().contains("model thoughts"));
        pair.process(&Event::Finished(Kind::Chat, true, "Done".into()));
        assert_eq!(pair.phase, Phase::Release);
        pair.turn = 1;
        pair.fail("interrupted");
        pair.process(&Event::Delta("late".into()));
        assert_eq!(pair.report()["outputs"][0]["turns"][0]["answer"], "answer");
        assert_eq!(pair.report()["outputs"][1]["turns"], json!([]));
        assert_eq!(pair.request["messages"][0]["content"], "Original");
    }
    #[test]
    fn repeated_prompt_waits_for_completed_turn_and_order_rotates() {
        let mut pair = Comparison {
            repeat: true,
            ..Default::default()
        };
        pair.start(4096);
        pair.phase = Phase::Streaming;
        pair.replies[0].push(Reply::default());
        pair.process(&Event::Delta("first".into()));
        pair.process(&Event::Finished(Kind::Chat, true, "Done".into()));
        assert_eq!(pair.phase, Phase::Send);
        assert!(pair.replies[0][0].summary().is_none());
        pair.replies[1].push(Reply {
            complete: true,
            ..Default::default()
        });
        pair.phase = Phase::Idle;
        pair.start(4096);
        assert_eq!(pair.first, 1);
    }
}
