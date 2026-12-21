//! Session-only conversations. Server control stays independent of chat navigation.
use super::*;
use serde_json::json;

#[derive(Default)]
pub struct Desk {
    recent: VecDeque<Conversation>,
    pub queued: bool,
    pub setup: Option<glimmer::Setup>,
    preferences: bool,
    number: u64,
}

struct Conversation {
    model: String,
    messages: Vec<Value>,
    stats: chat::Transcript,
    draft: String,
}

fn title(messages: &[Value], draft: &str) -> String {
    let text = messages
        .first()
        .and_then(|v| v["content"].as_str())
        .unwrap_or(draft);
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(64)
        .collect()
}

pub fn icon_button(ui: &mut Ui, stop: bool, enabled: bool, accent: Color32) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(35.), Sense::click());
    let centre = rect.center();
    let bg = if !enabled {
        BORDER
    } else if response.hovered() {
        accent.gamma_multiply(0.85)
    } else {
        accent
    };
    let ink = if enabled { BASE } else { MUTED };
    let p = ui.painter();
    p.circle_filled(centre, 17.5, bg);
    if stop {
        p.rect_filled(Rect::from_center_size(centre, Vec2::splat(12.)), 2., ink);
    } else {
        for (a, b) in [
            ((0., 7.), (0., -7.)),
            ((-6., -1.), (0., -7.)),
            ((6., -1.), (0., -7.)),
        ] {
            p.line_segment(
                [centre + vec2(a.0, a.1), centre + vec2(b.0, b.1)],
                Stroke::new(1.9_f32, ink),
            );
        }
    }
    let response = response.on_hover_text(if stop { "Stop" } else { "Send message" });
    enabled && response.on_hover_cursor(CursorIcon::PointingHand).clicked()
}

pub fn quiet(ui: &mut Ui, label: &str) -> Response {
    ui.add(
        Button::new(RichText::new(label).size(14.).color(WHITE))
            .frame_when_inactive(false)
            .corner_radius(9),
    )
}

pub fn composer(
    ui: &mut Ui,
    draft: &mut String,
    enabled: bool,
    enter_sends: bool,
    hint: &str,
) -> bool {
    let line = if enter_sends {
        Modifiers::SHIFT
    } else {
        Modifiers::NONE
    };
    let response = ScrollArea::vertical()
        .id_salt("draft")
        .max_height(84.)
        .show(ui, |ui| {
            ui.add_enabled(
                enabled,
                TextEdit::multiline(draft)
                    .frame(false)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .font(FontId::proportional(16.))
                    .margin(Margin::symmetric(7, 6))
                    .return_key(KeyboardShortcut::new(line, Key::Enter))
                    .hint_text(hint),
            )
        })
        .inner;
    enabled
        && enter_sends
        && response.has_focus()
        && ui.input(|i| i.modifiers.is_none() && i.key_pressed(Key::Enter))
}

pub fn compose_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_gray(26))
        .stroke(Stroke::new(1_f32, Color32::from_gray(68)))
        .corner_radius(23)
        .inner_margin(Margin::symmetric(13, 11))
}

/// Render only the local server's separately streamed reasoning. The caller
/// scopes IDs to this reply. Finish with a compact header that can be reopened.
pub(crate) fn thinking(ui: &mut Ui, text: &str, streaming: bool) {
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    CollapsingHeader::new(bold("Thinking", 14., MUTED))
        .id_salt(("thinking", streaming))
        .default_open(streaming)
        .show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt(("thinking-body", streaming))
                .max_height(175.)
                .stick_to_bottom(streaming)
                .show(ui, |ui| {
                    ui.add(
                        Label::new(RichText::new(text).size(14.).color(MUTED))
                            .wrap()
                            .selectable(true),
                    );
                });
        });
}

fn next_history(messages: &[Value], draft: &str, retry: bool) -> Option<(Vec<Value>, bool)> {
    if !retry {
        let text = draft.trim();
        if text.is_empty() {
            return None;
        }
        let mut items = messages.to_vec();
        items.push(json!({"role":"user","content":text}));
        return Some((items, false));
    }
    let pending = workspace::retry_history(messages)?;
    let last = messages.last()?;
    if chat::incomplete(last) {
        // Preserve the failed response and timings in the local transcript.
        // The prompt projection skips the failed pair, then sends this question once.
        let mut items = messages.to_vec();
        items.push(json!({"role":"user","content":pending.last()?["content"],"_retry":true}));
        return Some((items, last["_loop"] == true));
    }
    Some((pending.to_vec(), false))
}

impl Studio {
    pub fn switch_model(&mut self, id: String) {
        if self.release == id
            || self.engine.active(Kind::Chat)
            || self.engine.active(Kind::Server)
            || self.comparison.active()
        {
            return;
        }
        let draft = std::mem::take(&mut self.draft);
        self.stow();
        self.draft = draft;
        self.release = id;
        self.error = None;
    }

    fn stow(&mut self) {
        if self.messages.is_empty() && self.draft.trim().is_empty() {
            return;
        }
        let mut stats = chat::Transcript::default();
        self.chat.profile(&self.release).swap_transcript(&mut stats);
        self.desk.recent.push_front(Conversation {
            model: self.release.clone(),
            messages: std::mem::take(&mut self.messages),
            stats,
            draft: std::mem::take(&mut self.draft),
        });
        self.desk.recent.truncate(30);
        self.desk.number += 1;
    }

    fn open_chat(&mut self, index: Option<usize>) {
        if self.engine.active(Kind::Chat) || self.desk.queued {
            return;
        }
        let old = index.and_then(|i| self.desk.recent.remove(i));
        self.stow();
        if let Some(mut old) = old {
            self.release = old.model;
            self.messages = old.messages;
            self.draft = old.draft;
            self.chat
                .profile(&self.release)
                .swap_transcript(&mut old.stats);
        } else {
            self.draft.clear();
            self.chat.profile(&self.release).reset_usage();
        }
        self.error = None;
        self.tab = 2;
    }

    pub fn recents(&mut self, ui: &mut Ui, space: f32) {
        if space < 60. || self.desk.recent.is_empty() {
            return;
        }
        ui.add_space(7.);
        ui.label(small("  Recent chats"))
            .on_hover_text("Up to 30 conversations, held in memory until you close Studio.");
        let mut clicked = None;
        let available =
            !self.engine.active(Kind::Chat) && !self.desk.queued && !self.comparison.active();
        ScrollArea::vertical()
            .id_salt("recent-chats")
            .max_height(space - 37.)
            .show(ui, |ui| {
                for (i, item) in self.desk.recent.iter().enumerate() {
                    let same = !self.engine.active(Kind::Server) || self.release == item.model;
                    let name = title(&item.messages, &item.draft);
                    let entry = Button::new(RichText::new(&name).size(13.5))
                        .truncate()
                        .frame_when_inactive(false);
                    if ui
                        .add_enabled(available && same, entry)
                        .on_hover_text(format!("{} · {name}", item.model))
                        .on_disabled_hover_text(
                            "Finish this reply and unload a different model before switching.",
                        )
                        .clicked()
                    {
                        clicked = Some(i)
                    }
                }
            });
        if clicked.is_some() {
            self.open_chat(clicked);
        }
    }

    fn start_chat_model(&mut self, queued: bool) {
        let context = models::context(&self.release, &self.models.library, &self.capacity);
        match models::start(
            &self.release,
            &self.models.library,
            context,
            &mut self.engine,
            &mut self.capacity,
        ) {
            Ok(()) => {
                self.desk.queued = queued;
                self.error = None;
            }
            Err(error) => self.error = Some(error),
        }
    }

    pub fn submit_chat(&mut self, retry: bool) {
        self.desk.queued = false;
        let Some((mut history, protected)) = next_history(&self.messages, &self.draft, retry)
        else {
            return;
        };
        let context = models::context(&self.release, &self.models.library, &self.capacity);
        let profile = self.chat.profile(&self.release);
        let mut request = profile.request(&history, context);
        if self.models.library.get(&self.release).is_some() {
            chat::use_native_template(&mut request);
        }
        if protected {
            crate::chat_retry::protect(&mut request);
        }
        match self.engine.chat(request) {
            Ok(()) => {
                self.error = None;
                if !retry {
                    self.draft.clear();
                }
                profile.begin_reply(history.len(), context);
                history.push(json!({"role":"assistant","content":""}));
                self.messages = history;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn transcript(&mut self, ui: &mut Ui, chatting: bool) {
        let mut retry = false;
        let h = (ui.available_height() - 146.).max(90.);
        ScrollArea::vertical()
            .id_salt(("conversation", self.desk.number))
            .stick_to_bottom(true)
            .max_height(h)
            .min_scrolled_height(h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_min_height(h);
                for (i, m) in self.messages.iter().enumerate() {
                    let last = i + 1 == self.messages.len();
                    let text = m["content"].as_str().unwrap_or_default();
                    let looped = m["role"] == "assistant" && m["_loop"] == true;
                    let live = last && chatting;
                    ui.add_space(10.);
                    if m["role"] == "user" {
                        if m["_retry"] == true && !last {
                            ui.label(small("Retried the previous question"));
                            continue;
                        }
                        ui.with_layout(Layout::right_to_left(Align::TOP), |ui| {
                            ui.set_max_width(ui.available_width() * 0.80);
                            egui::Frame::new()
                                .fill(Color32::from_gray(44))
                                .corner_radius(17)
                                .inner_margin(Margin::symmetric(17, 12))
                                .show(ui, |ui| {
                                    ui.add(
                                        Label::new(RichText::new(text).size(16.))
                                            .wrap()
                                            .selectable(true),
                                    );
                                });
                        });
                    } else {
                        let thoughts = m["_thinking"].as_str().unwrap_or_default();
                        ui.horizontal(|ui| {
                            self.brand.mark(ui, self.brand.current, 21.);
                            ui.add(
                                Label::new(bold(
                                    models::title(&self.release, &self.models.library),
                                    15.,
                                    WHITE,
                                ))
                                .truncate(),
                            );
                            if live {
                                ui.spinner();
                                if !text.is_empty() || thoughts.trim().is_empty() {
                                    ui.label(small(if text.is_empty() {
                                        "Waiting for model…"
                                    } else {
                                        "Generating…"
                                    }));
                                }
                            }
                        });
                        ui.push_id(("reply", self.desk.number, i), |ui| {
                            thinking(ui, thoughts, live);
                            if looped {
                                ui.label(
                                    small("Stopped a repetitive reply. This turn stays out of future prompts.")
                                        .color(ERROR),
                                );
                                if !text.trim().is_empty() {
                                    ui.collapsing("Show stopped output", |ui| {
                                        ui.add(Label::new(text).wrap().selectable(true));
                                    });
                                }
                            } else if !text.trim().is_empty() {
                                crate::answer::show(ui, text);
                            } else if !live {
                                ui.label(small(
                                    "The model stopped before answering. This turn stays out of future prompts.",
                                ));
                            }
                            if !live {
                                self.chat.profile(&self.release).response_details(ui, i);
                            }
                        });
                    }
                    if !live {
                        ui.horizontal_wrapped(|ui| {
                            if !looped
                                && !text.trim().is_empty()
                                && ui.small_button("Copy").clicked()
                            {
                                ui.ctx().copy_text(text.to_owned());
                            }
                            if last && looped && self.release == glimmer::ID {
                                ui.label(small("Change the question to get a different greedy reply."));
                            } else if last && workspace::retry_history(&self.messages).is_some() {
                                let label = if looped {
                                    "Retry with repetition protection"
                                } else {
                                    "Retry"
                                };
                                retry = ui
                                    .add_enabled(self.engine.ready(), Button::new(label).small())
                                    .on_disabled_hover_text("Load the model before retrying.")
                                    .clicked();
                            }
                        });
                    }
                    ui.add_space(8.);
                }
            });
        if retry {
            self.submit_chat(true);
        }
    }

    pub fn serve(&mut self, ui: &mut Ui) {
        if self.comparison.active() {
            ui.label("Comparing local models. Your chat is preserved.");
            if ui.button("View comparison").clicked() {
                self.tab = 8;
            }
            return;
        }
        let c = self.brand.accent();
        let live = self.engine.active(Kind::Server);
        let ready = self.engine.ready();
        let chatting = self.engine.active(Kind::Chat);
        let empty = self.messages.is_empty();
        let context = models::context(&self.release, &self.models.library, &self.capacity);
        let native = self.models.library.get(&self.release).is_some();
        ui.horizontal(|ui| {
            if live {
                if ready {
                    ui.colored_label(Color32::from_rgb(119, 212, 174), "●");
                    ui.label(small("Local"));
                    if let Some(url) = &self.address
                        && quiet(ui, "Copy API URL").on_hover_text(url).clicked()
                    {
                        ui.ctx().copy_text(url.clone());
                    }
                } else {
                    ui.spinner();
                    if let Some(stage) = &self.desk.setup {
                        ui.label(small(stage.label()));
                    } else {
                        ui.label(small(if self.desk.queued {
                            "Loading to send…"
                        } else {
                            "Loading model…"
                        }));
                    }
                }
                let stop = if self.desk.setup.is_some() {
                    "Cancel"
                } else {
                    "Unload"
                };
                if quiet(ui, stop).clicked() {
                    self.desk.queued = false;
                    self.engine.stop(Kind::Server);
                    self.address = None;
                }
            } else if quiet(ui, "Load model")
                .on_hover_text(self.engine.launch_hint(&self.release))
                .clicked()
            {
                self.start_chat_model(false)
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if quiet(ui, "Settings").clicked() {
                    self.desk.preferences = true;
                }
                if quiet(ui, "New chat").clicked() {
                    self.open_chat(None);
                }
                if (ready || (self.release == glimmer::ID && (live || self.error.is_some())))
                    && quiet(ui, "Logs").clicked()
                {
                    self.tab = 3;
                }
            });
        });
        let width = ui.available_width().min(742.);
        let inset = ((ui.available_width() - width) * 0.5).round();
        let area = ui.available_rect_before_wrap().shrink2(vec2(inset, 0.));
        ui.scope_builder(UiBuilder::new().max_rect(area), |ui| {
            ui.set_min_width(ui.available_width());
            if empty {
                ui.add_space(((ui.available_height() - 195.) * 0.46).max(16.));
                ui.horizontal(|ui| {
                    let text = "How can I help?";
                    let font = FontId::proportional(28.);
                    let w = ui
                        .painter()
                        .layout_no_wrap(text.into(), font.clone(), WHITE)
                        .size()
                        .x;
                    ui.add_space(((ui.available_width() - w - 48.) / 2.).max(0.));
                    if self.brand.mark(ui, self.brand.current, 35.).clicked() {
                        self.tab = 4;
                    }
                    ui.label(RichText::new(text).font(font).color(WHITE));
                });
                ui.add_space(15.);
            } else {
                self.transcript(ui, chatting);
            }
            let mut send = false;
            let mut change = None;
            compose_frame().show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let old = self.chat.profile(&self.release).enter_sends();
                let enter = composer(
                    ui,
                    &mut self.draft,
                    !chatting && !self.desk.queued,
                    old,
                    "Ask anything",
                );
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.;
                    let glimmer = self.release == glimmer::ID;
                    if quiet(
                        ui,
                        if glimmer {
                            "Metal · KV8"
                        } else if native {
                            "Sampling"
                        } else {
                            "Low reasoning"
                        },
                    )
                    .on_hover_text(if glimmer {
                        "Low reasoning, greedy generation with a hidden-state draft"
                    } else if native {
                        "Use the model’s chat template."
                    } else {
                        "512 reasoning tokens · Generation settings"
                    })
                    .clicked()
                    {
                        self.desk.preferences = true;
                    }
                    if quiet(ui, &format!("{context} context")).clicked() {
                        self.desk.preferences = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let enabled =
                            !self.draft.trim().is_empty() && (ready || !live) && !self.desk.queued;
                        let click = icon_button(ui, chatting, chatting || enabled, c);
                        if chatting && click {
                            self.engine.stop(Kind::Chat);
                        } else {
                            send = enabled && (enter || click);
                        }
                        ui.add_enabled_ui(!live && !chatting, |ui| {
                            change = models::picker(
                                ui,
                                &self.release,
                                &self.models.library,
                                &self.capacity,
                            );
                        })
                        .response
                        .on_disabled_hover_text("Unload the current model to switch.");
                    });
                });
            });
            if let Some(model) = change {
                self.switch_model(model);
            } else if send {
                if ready {
                    self.submit_chat(false)
                } else {
                    self.start_chat_model(true)
                }
            }
            if !live && empty {
                ui.add_space(2.);
                ui.vertical_centered(|ui| {
                    let (plan, color) =
                        models::estimate(&self.release, &self.models.library, &self.capacity);
                    ui.label(RichText::new(plan).size(13.).color(if color == WHITE {
                        MUTED
                    } else {
                        color
                    }))
                    .on_hover_text(
                        "The fit check includes your RAM reserve. Change context in Settings.",
                    );
                    if !native
                        && !self
                            .engine
                            .launch_hint(&self.release)
                            .contains("local checkpoint")
                    {
                        ui.label(small(self.engine.launch_hint(&self.release)));
                    }
                });
            }
        });
        Window::new("Chat settings")
            .open(&mut self.desk.preferences)
            .collapsible(false)
            .resizable(true)
            .default_width(628.)
            .max_height(ui.ctx().content_rect().height() - 110.)
            .vscroll(true)
            .show(ui.ctx(), |ui| {
                ui.label(bold(
                    models::title(&self.release, &self.models.library),
                    17.,
                    WHITE,
                ));
                let context = if let Some(entry) = self.models.library.get(&self.release) {
                    self.capacity.generic_controls(ui, &entry.info, live)
                } else {
                    self.capacity.controls(ui, &self.release, live)
                };
                ui.label(small(self.engine.launch_hint(&self.release)));
                ui.separator();
                if self.release == glimmer::ID {
                    self.chat.profile(&self.release).glimmer_controls(ui);
                } else {
                    self.chat.profile(&self.release).controls(ui, context);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Downloads Glimmer 11 GB on first use and requires Apple Metal"]
    fn glimmer_studio_chat() {
        let ctx = egui::Context::default();
        let mut studio = Studio::new(&ctx);
        let reference: Value = serde_json::from_slice(
            &std::fs::read(
                root().join("research/results/glimmer_draft_2026_12_20/conversation-serial.json"),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(models::choices(&studio.models.library).any(|id| id == glimmer::ID));
        studio.switch_model(glimmer::ID.into());
        let mut deadline = std::time::Instant::now() + Duration::from_secs(3600);
        let mut loaded = false;
        for (i, turn) in reference["chats"].as_array().unwrap().iter().enumerate() {
            studio.draft = turn["prompt"].as_str().unwrap().to_owned();
            if i == 0 {
                studio.start_chat_model(true);
            } else {
                studio.submit_chat(false);
            }
            let mut streamed = false;
            let mut stage = String::new();
            loop {
                studio.handle(&ctx);
                if let Some(progress) = &studio.desk.setup
                    && stage != progress.label()
                {
                    stage = progress.label();
                    println!("{stage}");
                }
                if !loaded && studio.engine.ready() {
                    loaded = true;
                    deadline = std::time::Instant::now() + Duration::from_secs(360);
                }
                assert!(studio.error.is_none(), "{:?}", studio.error);
                assert!(std::time::Instant::now() < deadline, "Glimmer timed out");
                if studio.engine.active(Kind::Chat) {
                    streamed |= studio.messages.last().is_some_and(|m| {
                        m["_thinking"].as_str().is_some_and(|text| !text.is_empty())
                    });
                } else if !studio.desk.queued {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            assert!(streamed && studio.engine.ready() && studio.address.is_some());
            let answer = studio.messages.last().unwrap();
            assert!(answer["content"].as_str().unwrap().trim() == turn["answer"].as_str().unwrap());
            println!(
                "Glimmer turn {} matched serial KV8, including separate thinking events",
                i + 1
            );
        }
        assert_eq!(studio.messages.len(), 4);
        studio.engine.stop(Kind::Server);
        while studio.engine.active(Kind::Server) {
            studio.handle(&ctx);
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!studio.engine.ready() && studio.address.is_none());
        studio.switch_model("12gb".into());
        assert_eq!(studio.release, "12gb");
        assert_eq!(studio.capacity.context(), 8192);
    }

    #[test]
    fn live_thoughts_open_then_collapse_and_blank_thoughts_take_no_space() {
        let ctx = egui::Context::default();
        crate::style::configure(&ctx);
        ctx.style_mut(|style| style.animation_time = 0.);
        let height = |text: &str, streaming| {
            let mut height = 0.;
            let output = ctx.run(Default::default(), |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.scope(|ui| {
                        ui.set_max_width(300.);
                        let start = ui.cursor().top();
                        thinking(ui, text, streaming);
                        height = ui.cursor().top() - start;
                        assert!(ui.min_rect().width() <= 301.);
                    });
                });
            });
            assert!(output.platform_output.commands.is_empty());
            height
        };
        let thoughts = "Thinking aloud. ".repeat(250);
        let live = height(&thoughts, true);
        let finished = height(&thoughts, false);
        assert!(finished > 0. && live > finished && live < 250.);
        assert_eq!(height("  ", true), 0.);
    }

    #[test]
    fn completed_thinking_can_be_reopened_and_closed() {
        let ctx = egui::Context::default();
        crate::style::configure(&ctx);
        ctx.style_mut(|style| style.animation_time = 0.);
        let mut point = pos2(0., 0.);
        let mut render = |events| {
            let mut height = 0.;
            let _ = ctx.run(
                RawInput {
                    events,
                    ..Default::default()
                },
                |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        let start = ui.cursor().min;
                        point = start + vec2(14., 10.);
                        ui.push_id(("reply", 0, 1), |ui| {
                            thinking(ui, "Step one.\nStep two.\nStep three.", false);
                        });
                        height = ui.cursor().top() - start.y;
                    });
                },
            );
            (point, height)
        };
        let (pos, closed) = render(vec![]);
        let mut click = || {
            let press = |pressed| egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            render(vec![egui::Event::PointerMoved(pos), press(true)]);
            render(vec![press(false)]);
            render(vec![]).1
        };
        assert!(click() > closed + 20.);
        assert_eq!(click(), closed);
    }

    #[test]
    fn only_retrying_a_loop_applies_protection_and_replays_the_question_once() {
        let messages = [
            json!({"role":"user","content":"First"}),
            json!({"role":"assistant","content":"Done","_thinking":"first thought"}),
            json!({"role":"user","content":"Second"}),
            json!({"role":"assistant","content":"loop loop","_thinking":"second thought","_loop":true}),
        ];
        let profile = chat::Profile::default();
        for (retry, question) in [(true, "Second"), (false, "Third")] {
            let (history, protected) = next_history(&messages, " Third ", retry).unwrap();
            assert_eq!(protected, retry);
            assert_eq!(&history[..4], &messages);
            assert_eq!(
                profile.request(&history, 4096)["messages"],
                json!([
                    {"role":"user","content":"First"},
                    {"role":"assistant","content":"Done"},
                    {"role":"user","content":question}
                ])
            );
        }
    }

    #[test]
    fn retry_keeps_only_incomplete_attempts_in_local_history() {
        let mut messages = [
            json!({"role":"user","content":"Question"}),
            json!({"role":"assistant","content":"","_thinking":"Incomplete"}),
        ];
        let (history, protected) = next_history(&messages, "", true).unwrap();
        assert!(!protected);
        assert_eq!(&history[..2], &messages);
        assert_eq!(
            chat::Profile::default().request(&history, 4096)["messages"],
            json!([messages[0]])
        );
        messages[1]["content"] = json!("Answer");
        let (history, protected) = next_history(&messages, "", true).unwrap();
        assert!(!protected);
        assert_eq!(history, messages[..1]);
        assert!(next_history(&messages, "  ", false).is_none());
        assert!(next_history(&[], "", true).is_none());
    }

    #[test]
    fn titles_come_from_the_first_message_or_an_unsent_draft() {
        assert_eq!(title(&[], "  Draft\ntext  "), "Draft text");
        assert_eq!(title(&[json!({"content":"Hello 🌍"})], "other"), "Hello 🌍");
        assert_eq!(title(&[], "é".repeat(500).as_str()).chars().count(), 64);
    }
}
