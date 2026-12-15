use super::*;
use serde_json::json;

const TIERS: [&str; 7] = ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"];
fn toggle(tiers: &mut Vec<String>, tier: &str) {
    if tiers.iter().any(|v| v == tier) {
        tiers.retain(|t| t != tier)
    } else {
        tiers.push(tier.into());
        tiers.sort()
    }
}

fn select_backend(run: &mut Run, remote: bool) {
    if remote != run.colab.enabled {
        run.use_volume_model(false);
        run.colab.upload_model = false;
        run.colab.enabled = remote;
    }
}

fn colab_controls(ui: &mut Ui, cloud: &mut engine::Colab) {
    ui.horizontal_wrapped(|ui| {
        if ui
            .radio(cloud.new_gpu.is_none(), "Existing session")
            .clicked()
        {
            cloud.new_gpu = None;
        }
        if ui
            .add_enabled(
                cloud.volume_model.is_none(),
                RadioButton::new(cloud.new_gpu.is_some(), "New GPU"),
            )
            .on_disabled_hover_text("Deselect Use mounted model to request a new GPU.")
            .clicked()
        {
            cloud.new_gpu.get_or_insert("T4");
            cloud.volume = engine::Volume::Runtime;
        }
        if let Some(gpu) = &mut cloud.new_gpu {
            ComboBox::from_id_salt("colab-gpu")
                .selected_text(*gpu)
                .show_ui(ui, |ui| {
                    for option in engine::GPUS {
                        ui.selectable_value(gpu, option, option);
                    }
                });
        } else {
            ui.add(
                TextEdit::singleline(&mut cloud.session)
                    .hint_text("Colab session name")
                    .desired_width((ui.available_width() - 22.).max(155.))
                    .margin(Margin::symmetric(10, 7)),
            );
        }
    });
    if cloud.new_gpu.is_some() {
        ui.label(small(
            "A new GPU uses the runtime disk and may consume compute units. Choose an existing session to use a mounted volume.",
        ));
    }
    ui.label(small(
        "Colab receives the recipe and selected input data. Reconnect uses the saved receipt.json.",
    ));
}

fn model_and_data(ui: &mut Ui, run: &mut Run) {
    let remote = run.colab.enabled;
    let archive = remote && run.colab.volume != engine::Volume::Runtime;
    card(ui, |ui| {
        ui.label(bold("Model and data", 18., WHITE));
        ui.add_space(1.);
        field(
            ui,
            "Recipe",
            &mut run.recipe,
            "Choose a RotQuant recipe",
            false,
        );
        let mut mounted = remote && run.colab.volume_model.is_some();
        if (archive || mounted)
            && ui
                .add_enabled(
                    mounted || matches!(run.colab.volume_path(), Ok(Some(_))),
                    Checkbox::new(&mut mounted, "Use mounted model"),
                )
                .on_disabled_hover_text("Select an existing session and a mounted folder.")
                .changed()
        {
            run.use_volume_model(mounted);
        }
        if mounted && let Some(name) = &mut run.colab.volume_model {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [124., 32.],
                    Label::new(small("Model folder")).halign(Align::Min),
                );
                ui.add(
                    TextEdit::singleline(name)
                        .desired_width(f32::INFINITY)
                        .hint_text("Folder name, e.g. qwen35-4b")
                        .margin(Margin::symmetric(10, 8)),
                );
            });
            match run.volume_model_path() {
                Ok(Some(path)) => {
                    ui.add(Label::new(mono(path, WHITE)).wrap().selectable(true));
                }
                Err(msg) => {
                    ui.colored_label(ERROR, msg);
                }
                _ => {}
            }
            ui.label(small("Place the safetensors, tokenizer and config together in this folder. Colab stages them on runtime disk and runs offline."));
        } else {
            field(
                ui,
                "Source model",
                &mut run.model,
                if remote {
                    "Hub ID such as Qwen/Qwen2.5-0.5B or local folder"
                } else {
                    "Local Hugging Face directory or leave blank for recipe"
                },
                true,
            );
        }
        if remote {
            ui.horizontal_wrapped(|ui| {
                ui.add_enabled(
                    !mounted,
                    Checkbox::new(&mut run.colab.upload_model, "Upload local model to Colab"),
                );
                ui.checkbox(
                    &mut run.colab.weights,
                    if archive {
                        "Archive and download checkpoints"
                    } else {
                        "Download checkpoints"
                    },
                )
                .on_hover_text(
                    "Retrieve weights as well as reports. Enable this before starting the run.",
                );
            });
            if archive {
                ui.label(small("Each run gets a separate archive. Keep receipt.json and .volume-key together for recovery. Temporary files use the runtime disk."));
            }
        }
        field(
            ui,
            "Development",
            &mut run.data,
            if mounted {
                "Choose a development file for the offline study"
            } else {
                "Development JSONL from the recipe"
            },
            false,
        );
        ui.collapsing("Storage and network", |ui| {
            field(
                ui,
                "Results",
                &mut run.output_root,
                "Recipe output directory",
                true,
            );
            if !remote {
                field(
                    ui,
                    "Model cache",
                    &mut run.cache_dir,
                    "Recipe cache directory",
                    true,
                );
            }
            field(
                ui,
                "Holdout ledger",
                &mut run.holdout_ledger,
                "Recipe SQLite file",
                false,
            );
            if mounted {
                ui.label(small("Mounted models always use offline mode."));
            } else if remote {
                ui.checkbox(&mut run.colab.offline, "Use only cached Hub files on Colab");
            } else {
                ui.checkbox(&mut run.offline, "Force local files only");
                ui.label(small("The recipe can also require offline operation."));
            }
        });
    });
}

fn retry_history(messages: &[Value]) -> Option<&[Value]> {
    let (last, previous) = messages.split_last()?;
    let pending = if last["role"] == "assistant" {
        previous
    } else {
        messages
    };
    pending
        .last()
        .is_some_and(|m| m["role"] == "user")
        .then_some(pending)
}

impl Studio {
    pub fn load_report(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("Report", &["json"])
            .pick_file()
        {
            let load = || -> Result<Value, String> {
                let meta = p.metadata().map_err(|e| e.to_string())?;
                if !meta.is_file() || meta.len() > 16 * 1024 * 1024 {
                    return Err("Choose a local JSON report under 16 MiB.".into());
                }
                let r: Value =
                    serde_json::from_slice(&std::fs::read(&p).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                if !r.is_object() {
                    return Err("Expected a RotQuant JSON report.".into());
                }
                Ok(r)
            };
            match load() {
                Ok(report) => {
                    self.report = Some(report);
                    self.error = None;
                    self.log(format!("Opened {}", p.display()))
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
    fn start(&mut self, plan: bool) {
        if let Err(e) = self.run.check_volume_model(!plan) {
            self.error = Some(e);
            return;
        }
        let prepared = match self.planner.prepare(&self.run, &crate::root()) {
            Ok(run) => run,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        let r = if plan {
            self.engine.start_plan(&prepared)
        } else {
            self.engine.start_study(&prepared)
        };
        match r {
            Ok(()) => {
                self.running_plan = plan;
                self.error = None;
                self.report = None;
                self.log(if plan {
                    "Inspecting model".into()
                } else {
                    format!("Starting study on {}", self.run.tiers.join(", "))
                });
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn reconnect(&mut self, restore: bool) {
        let Some(receipt) = rfd::FileDialog::new()
            .set_title(if restore {
                "Choose the receipt for a saved volume archive"
            } else {
                "Reconnect to a Colab run"
            })
            .add_filter("Colab receipt.json", &["json"])
            .pick_file()
        else {
            return;
        };
        let result = if restore {
            self.engine.restore(&receipt, &self.run.colab)
        } else {
            self.engine.reconnect(&receipt, self.run.colab.weights)
        };
        match result {
            Ok(()) => {
                self.running_plan = false;
                self.error = None;
                self.report = None;
                self.log(if restore {
                    format!(
                        "Restoring archive on {} using {}",
                        self.run.colab.session.trim(),
                        receipt.display()
                    )
                } else {
                    format!("Reconnecting with {}", receipt.display())
                });
            }
            Err(e) => self.error = Some(e),
        }
    }

    pub fn optimise(&mut self, ui: &mut Ui) {
        let active = self.engine.active(Kind::Job);
        let c = self.brand.accent();
        ui.label(small(
            "Compare size and perplexity. Each trial guides the next.",
        ));
        ui.add_space(6.);
        ui.add_enabled_ui(!active, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(small("Run on"));
                let mut remote = self.run.colab.enabled;
                ui.selectable_value(&mut remote, false, "Local");
                ui.selectable_value(&mut remote, true, "Google Colab");
                select_backend(&mut self.run, remote);
                if self.run.colab.enabled
                    && ui
                        .button("Reconnect")
                        .on_hover_text("Open receipt.json from a previous Colab run")
                        .clicked()
                {
                    self.reconnect(false);
                }
                if self.run.colab.enabled && self.run.colab.new_gpu.is_none()
                    && ui.add_enabled(self.run.colab.existing_session().is_ok(), Button::new("Restore archive"))
                        .on_hover_text("Choose the original receipt.json after mounting the same volume on this replacement session.")
                        .on_disabled_hover_text("Enter the replacement session name and mount the original volume first.")
                        .clicked() {
                    self.reconnect(true);
                }
            });
            self.planner.controls(ui, &mut self.run, c);
        });
        let active = self.engine.active(Kind::Job);
        if self.run.colab.enabled {
            card(ui, |ui| {
                ui.add_enabled_ui(
                    !active
                        && !self.engine.active(Kind::Storage)
                        && !self.engine.active(Kind::Mount),
                    |ui| {
                        colab_controls(ui, &mut self.run.colab);
                    },
                );
                self.storage
                    .show(ui, &mut self.run.colab, &mut self.engine, c);
            });
        } else {
            self.storage = Default::default();
        }
        ui.add_enabled_ui(!active, |ui| {
            let run = &mut self.run;
            model_and_data(ui, run);
            ui.add_space(2.);
            card(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(bold("Precision tiers", 18., WHITE));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("All tiers").clicked() {
                            run.tiers = TIERS.map(String::from).to_vec()
                        }
                        if ui.small_button("Clear").clicked() {
                            run.tiers.clear()
                        }
                    });
                });
                let width =
                    ((ui.available_width() - 6. * ui.spacing().item_spacing.x) / 7.).floor();
                ui.horizontal(|ui| {
                    for tier in TIERS {
                        let selected = run.tiers.iter().any(|t| t == tier);
                        let (bg, fg) = if selected { (c, BASE) } else { (BORDER, WHITE) };
                        let b = Button::new(bold(tier, 15., fg)).fill(bg).corner_radius(7);
                        if ui.add_sized([width, 39.], b).clicked() {
                            toggle(&mut run.tiers, tier)
                        }
                    }
                });
                ui.label(small(
                    "Each tier sets the starting weight precision. RQ1 is experimental.",
                ));
                ui.add_space(2.);
                ui.horizontal(|ui| {
                    ui.label("Rounds per tier");
                    ui.add(DragValue::new(&mut run.rounds).range(1..=32));
                    ui.label(mono(
                        format!(" UP TO {} TRIALS", run.rounds as usize * run.tiers.len()),
                        MUTED,
                    ));
                });
                ui.separator();
                ui.checkbox(&mut run.confirm, "Confirm finalists on fresh holdouts");
                if run.confirm {
                    field(
                        ui,
                        "Fresh batches",
                        &mut run.holdout_data,
                        "One unused JSONL batch per tier",
                        true,
                    );
                    ui.label(small(
                        "All finalists are frozen before the first confirmation batch is opened.",
                    ));
                } else {
                    ui.label(small("Development only. No holdout data will be consumed."));
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            if active {
                let remote = self.engine.remote_job();
                ui.spinner();
                ui.label(if remote && self.engine.receipt().is_none() {
                    "Preparing Colab job"
                } else if remote {
                    "Monitoring Colab job"
                } else if self.running_plan {
                    "Inspecting model"
                } else {
                    "Study running"
                });
                if ui.button("View log").clicked() {
                    self.tab = 3
                }
                if ui
                    .add_enabled(
                        !remote || self.engine.receipt().is_some(),
                        Button::new(if remote { "Detach" } else { "Stop" }),
                    )
                    .clicked()
                {
                    self.engine.stop(Kind::Job)
                }
            } else {
                let allocate = self.run.colab.enabled && self.run.colab.new_gpu.is_some();
                let start = if allocate {
                    "Request GPU and start"
                } else {
                    "Start study"
                };
                let inspect = if allocate {
                    "Request GPU and inspect"
                } else {
                    "Inspect model"
                };
                if ui
                    .add_enabled(!self.run.tiers.is_empty(), action(start, c))
                    .clicked()
                {
                    self.start(false)
                }
                if ui
                    .button(inspect)
                    .on_hover_text(
                        "Read model metadata and estimate capacity without launching a study",
                    )
                    .clicked()
                {
                    self.start(true)
                }
                if self.run.tiers.is_empty() {
                    ui.label(small("Choose at least one tier."));
                }
            }
        });
        if let Some(path) = self.engine.receipt() {
            ui.horizontal_wrapped(|ui| {
                ui.label(small("Submitted work continues on Colab after you detach."));
                if ui.small_button("Copy receipt path").clicked() {
                    ui.ctx().copy_text(path.display().to_string());
                }
            });
        } else if self.engine.remote_job() {
            ui.label(small(
                "Keep Studio open until Colab accepts the job and the receipt is ready.",
            ));
        }
        if active && let Some(s) = self.activity.back() {
            ui.add(Label::new(mono(s, MUTED)).truncate());
        }
    }
    pub fn serve(&mut self, ui: &mut Ui) {
        let c = self.brand.accent();
        let live = self.engine.active(Kind::Server);
        let ready = self.engine.ready();
        let chatting = self.engine.active(Kind::Chat);
        ui.label(small(
            "Qwen4-35B-A3B   /   Patched llama.cpp   /   Metal   /   Low reasoning",
        ));
        ui.add_space(4.);
        let top = ui.cursor().top();
        let context = self.capacity.controls(ui, self.release, live);
        let controls_height = ui.cursor().top() - top;
        ui.columns(2, |cols| {
            for (col, (id, title, size)) in cols.iter_mut().zip([
                ("12gb", "12 GB", "11.994 GB"),
                ("15gb", "15 GB", "14.998 GB"),
            ]) {
                let selected = self.release == id;
                let edge = if selected { c } else { BORDER };
                let panel = egui::Frame::new()
                    .fill(PANEL)
                    .inner_margin(17)
                    .corner_radius(11)
                    .stroke(Stroke::new(1_f32, edge))
                    .show(col, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(bold(title, 22., if selected { c } else { WHITE }));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(mono(
                                    if selected { "SELECTED" } else { "RELEASE" },
                                    if selected { c } else { MUTED },
                                ));
                            });
                        });
                        ui.label(small(format!("{size}   /   Published hybrid")));
                    });
                if !live
                    && panel
                        .response
                        .interact(Sense::click())
                        .on_hover_cursor(CursorIcon::PointingHand)
                        .clicked()
                    && !selected
                {
                    self.release = id;
                    self.messages.clear();
                    self.chat.profile(id).reset_usage();
                    self.error = None;
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            if live {
                if ui.button("Stop server").clicked() {
                    self.engine.stop(Kind::Server);
                    self.address = None
                }
                if let Some(url) = &self.address {
                    ui.label(mono(url, c));
                    if ui.small_button("Copy URL").clicked() {
                        ui.ctx().copy_text(url.clone())
                    }
                } else {
                    ui.spinner();
                    ui.label(small("Preparing model and verifying files"));
                }
                if ui.small_button("View log").clicked() {
                    self.tab = 3
                }
            } else {
                if ui.add(action("Start server", c)).clicked() {
                    self.error = self
                        .engine
                        .start_server_with_context(self.release, context)
                        .err();
                }
                ui.label(small(self.engine.launch_hint(self.release)));
            }
        });
        let profile = self.chat.profile(self.release);
        let mut submission = None;
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(bold("Chat", 18., WHITE));
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            !chatting && !self.messages.is_empty(),
                            Button::new("Clear chat"),
                        )
                        .clicked()
                    {
                        self.messages.clear();
                        profile.reset_usage();
                    }
                });
            });
            profile.controls(ui, context);
            let h = (ui.ctx().content_rect().height() - 498. - controls_height).max(135.);
            ScrollArea::vertical()
                .id_salt("transcript")
                .stick_to_bottom(true)
                .min_scrolled_height(h)
                .max_height(h)
                .show(ui, |ui| {
                    ui.set_min_height(h);
                    if self.messages.is_empty() {
                        ui.add_space(h * 0.32);
                        ui.vertical_centered(|ui| {
                            ui.label(bold(
                                if ready {
                                    "Ready for a message"
                                } else {
                                    "Start a model to chat"
                                },
                                19.,
                                WHITE,
                            ));
                            ui.label(small("Messages stay on this Mac."));
                        });
                    }
                    for (index, m) in self.messages.iter().enumerate() {
                        let user = m["role"] == "user";
                        let last = index + 1 == self.messages.len();
                        let content = m["content"].as_str().unwrap_or_default();
                        ui.horizontal_wrapped(|ui| {
                            ui.label(mono(if user { "YOU" } else { "ROTQUANT" }, c));
                            if !content.is_empty() && ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(content.to_owned());
                            }
                            if last
                                && ready
                                && !chatting
                                && let Some(turn) = retry_history(&self.messages)
                                && ui.small_button("Retry").clicked()
                            {
                                submission = Some((turn.to_vec(), false));
                            }
                        });
                        if chatting && last && !user && content.is_empty() {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label(small("Generating…"));
                            });
                        } else {
                            ui.add(Label::new(content).wrap().selectable(true));
                        }
                        if !user && !(last && chatting) {
                            profile.response_details(ui, index);
                        }
                        ui.add_space(5.);
                    }
                });
            ui.separator();
            ui.horizontal(|ui| {
                let w = ui.available_width() - 110.;
                let send_key = profile.enter_sends();
                let line_break = if send_key {
                    Modifiers::SHIFT
                } else {
                    Modifiers::NONE
                };
                let edit = ui.add_enabled(
                    ready && !chatting,
                    TextEdit::multiline(&mut self.draft)
                        .desired_rows(1)
                        .return_key(KeyboardShortcut::new(line_break, Key::Enter))
                        .desired_width(w)
                        .margin(Margin::same(10))
                        .hint_text("Message Qwen4"),
                );
                if chatting {
                    if ui.button("Stop").clicked() {
                        self.engine.stop(Kind::Chat);
                    }
                } else {
                    let enter = send_key
                        && edit.has_focus()
                        && ui.input(|i| i.modifiers.is_none() && i.key_pressed(Key::Enter));
                    let send = ready && !self.draft.trim().is_empty();
                    let button = ui.add_enabled(
                        send,
                        Button::new(bold("Send", 14., BASE))
                            .fill(c)
                            .min_size(vec2(72., 36.)),
                    );
                    if (button.clicked() || enter) && send {
                        let mut history = self.messages.clone();
                        history.push(json!({"role":"user","content":self.draft.trim()}));
                        submission = Some((history, true));
                    }
                }
            });
        });
        if let Some((history, clear_draft)) = submission {
            match self.engine.chat(profile.request(&history, context)) {
                Ok(()) => {
                    self.error = None;
                    if clear_draft {
                        self.draft.clear();
                    }
                    profile.begin_reply(history.len(), context);
                    self.messages = history;
                    self.messages.push(json!({"role":"assistant","content":""}));
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
    pub fn logs(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            for (kind, name) in [
                (
                    Kind::Job,
                    if self.engine.remote_job() {
                        "Detach"
                    } else {
                        "Stop study"
                    },
                ),
                (Kind::Chat, "Stop chat"),
                (Kind::Server, "Stop server"),
                (Kind::Storage, "Stop storage check"),
            ] {
                let can_stop = kind != Kind::Job
                    || !self.engine.remote_job()
                    || self.engine.receipt().is_some();
                if self.engine.active(kind) && ui.add_enabled(can_stop, Button::new(name)).clicked()
                {
                    self.engine.stop(kind)
                }
            }
        });
        card(ui, |ui| {
            if self.activity.is_empty() {
                ui.label(small("No activity in this session."));
            }
            ScrollArea::vertical()
                .id_salt("logs")
                .stick_to_bottom(true)
                .max_height((ui.ctx().content_rect().height() - 194.).max(200.))
                .show(ui, |ui| {
                    for line in &self.activity {
                        ui.add(Label::new(mono(line, WHITE)).wrap().selectable(true));
                    }
                });
        });
    }
}

#[test]
fn backend_switch_restores_the_direct_source_and_requires_fresh_upload_consent() {
    let mut run = Run {
        model: "/local/model".into(),
        ..Default::default()
    };
    select_backend(&mut run, true);
    run.colab.upload_model = true;
    run.use_volume_model(true);
    run.colab.volume_model = Some("different-model".into());
    select_backend(&mut run, false);
    assert_eq!(run.model, "/local/model");
    select_backend(&mut run, true);
    assert!(run.colab.volume_model.is_none() && !run.colab.upload_model);
}

#[test]
fn tier_selection_stays_sorted_and_unique() {
    let mut selected = vec![];
    for v in ["RQ5", "RQ1", "RQ2", "RQ2"] {
        toggle(&mut selected, v)
    }
    assert_eq!(selected, ["RQ1", "RQ5"]);
}

#[test]
fn retry_replaces_only_the_latest_assistant_answer() {
    let messages = [
        json!({"role":"user","content":"first"}),
        json!({"role":"assistant","content":"answer"}),
        json!({"role":"user","content":"next"}),
        json!({"role":"assistant","content":"partial"}),
    ];
    assert_eq!(retry_history(&messages), Some(&messages[..3]));
    assert_eq!(retry_history(&messages[..3]), Some(&messages[..3]));
    assert!(retry_history(&[]).is_none());
}
