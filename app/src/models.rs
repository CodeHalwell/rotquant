//! One model selection shared by the library, chat and paired comparisons.
use super::*;
use crate::library::{Entry, Library};
use std::sync::mpsc::{self, Receiver, TryRecvError};

pub const RELEASES: [&str; 2] = ["12gb", "15gb"];

pub fn title(id: &str, library: &Library) -> String {
    match id {
        glimmer::ID => "Glimmer 1.5  ·  11 GB".to_owned(),
        "12gb" => "Qwen4  ·  12 GB".to_owned(),
        "15gb" => "Qwen4  ·  15 GB".to_owned(),
        id => library
            .get(id)
            .map_or_else(|| "Missing model".into(), |entry| entry.info.name.clone()),
    }
}

pub fn context(id: &str, library: &Library, capacity: &hardware::Capacity) -> u32 {
    if id == glimmer::ID {
        return glimmer::CONTEXT;
    }
    library.get(id).map_or_else(
        || capacity.context(),
        |entry| capacity.generic_context(&entry.info),
    )
}

pub fn estimate(id: &str, library: &Library, capacity: &hardware::Capacity) -> (String, Color32) {
    library.get(id).map_or_else(
        || capacity.estimate(id),
        |entry| capacity.generic_estimate(&entry.info),
    )
}

pub fn start(
    id: &str,
    library: &Library,
    context: u32,
    engine: &mut Engine,
    capacity: &mut hardware::Capacity,
) -> Result<(), String> {
    if let Some(entry) = library.get(id) {
        engine.start_gguf(entry, context)?;
        capacity.generic_loading(&entry.info, context);
    } else {
        engine.start_server_with_context(id, context)?;
        capacity.loading(id, context);
    }
    Ok(())
}

pub fn choices(library: &Library) -> impl Iterator<Item = &str> {
    RELEASES
        .into_iter()
        .chain([glimmer::ID])
        .chain(library.list().iter().map(|entry| entry.id.as_str()))
}

pub fn picker(
    ui: &mut Ui,
    id: &str,
    library: &Library,
    capacity: &hardware::Capacity,
) -> Option<String> {
    let mut choice = None;
    let full = title(id, library);
    let mut short: String = full.chars().take(22).collect();
    if full != short {
        short.push('…');
    }
    ComboBox::from_id_salt("choose-model")
        .selected_text(short)
        .width(if RELEASES.contains(&id) { 150. } else { 192. })
        .show_ui(ui, |ui| {
            ui.set_max_width(370.);
            for candidate in choices(library) {
                let (plan, _) = estimate(candidate, library, capacity);
                let label = title(candidate, library);
                let path = library.get(candidate).map(|e| e.path.display().to_string());
                if ui
                    .selectable_label(id == candidate, format!("{label}\n{plan}"))
                    .on_hover_text(path.unwrap_or(label))
                    .clicked()
                    && candidate != id
                {
                    choice = Some(candidate.to_owned());
                }
            }
        })
        .response
        .on_hover_text(full);
    choice
}

type RegistryResult = Result<(Library, String), String>;
#[derive(Default)]
pub struct Models {
    pub library: Library,
    sources: sources::Sources,
    compression: bool,
    filter: String,
    notice: Option<Result<String, String>>,
    saving: Option<Receiver<RegistryResult>>,
}

impl Models {
    fn edit(
        &mut self,
        ctx: &Context,
        mut op: impl FnMut(&mut Library) -> Result<String, String> + Send + 'static,
    ) {
        if self.saving.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let mut library = self.library.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = op(&mut library).map(|msg| (library, msg));
            let _ = tx.send(result);
            ctx.request_repaint();
        });
        self.saving = Some(rx);
        self.notice = None;
    }

    pub fn tick(&mut self) {
        let Some(rx) = &self.saving else {
            return;
        };
        let result = match rx.try_recv() {
            Ok(done) => done,
            Err(TryRecvError::Empty) => return,
            Err(_) => Err("Model inspection stopped. Please retry.".into()),
        };
        self.saving = None;
        self.notice = Some(result.map(|(library, msg)| {
            self.library = library;
            msg
        }));
    }
}

fn description(entry: &Entry) -> String {
    let info = &entry.info;
    let ctx = info
        .context
        .map_or_else(|| "context unknown".into(), |n| format!("{n} context"));
    let template = if info.chat_template {
        "embedded chat template"
    } else {
        "no embedded chat template"
    };
    format!(
        "{}   ·   {:.3} GB   ·   {ctx}   ·   {template}",
        info.architecture,
        info.bytes as f64 / 1e9
    )
}

impl Studio {
    pub fn models_page(&mut self, ui: &mut Ui) {
        let c = self.brand.accent();
        let state = &mut self.models;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut state.compression, false, "Chat models");
            ui.selectable_value(&mut state.compression, true, "Compression sources");
        });
        ui.add_space(6.);
        if state.compression {
            let busy = [Kind::Job, Kind::Storage, Kind::Mount]
                .into_iter()
                .any(|kind| self.engine.active(kind));
            if busy {
                ui.label(small(
                    "Finish the current operation before changing the study.",
                ));
            }
            let draft = ui
                .add_enabled_ui(!busy, |ui| {
                    state.sources.show(ui, &root(), c, self.agent.can_plan())
                })
                .inner;
            if std::mem::take(&mut state.sources.requested_url) {
                self.agent.prepare_url();
                self.tab = 7;
            } else if let Some(index) = state.sources.requested_plan.take() {
                self.agent.prepare_recipe(index);
                self.tab = 7;
            }
            if let Some(draft) = draft
                && !busy
            {
                self.example = Default::default();
                self.run = draft;
                self.planner = Default::default();
                self.storage = Default::default();
                self.report = None;
                self.error = None;
                self.tab = 0;
            }
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    state.saving.is_none() && state.library.error().is_none(),
                    action("Add GGUF", c),
                )
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_title("Choose a local GGUF")
                    .add_filter("GGUF", &["gguf"])
                    .pick_file()
            {
                state.edit(ui.ctx(), move |library| {
                    let id = library.add(&path)?;
                    Ok(format!(
                        "Added {} to this Mac’s library.",
                        title(&id, library)
                    ))
                });
            }
            ui.add(
                TextEdit::singleline(&mut state.filter)
                    .hint_text("Find a model or architecture")
                    .desired_width(238.),
            );
        });
        ui.label(small("Add a single-file GGUF from this Mac. Studio saves its location and checks it again at load time."));
        if let Some(reason) = state.library.error() {
            ui.colored_label(ERROR, reason);
        }
        if state.saving.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(small("Updating local library…"));
            });
        }
        if let Some(notice) = &state.notice {
            match notice {
                Ok(msg) => ui.colored_label(c, msg),
                Err(error) => ui.colored_label(ERROR, error),
            };
        }
        let busy = self.engine.active(Kind::Server)
            || self.engine.active(Kind::Chat)
            || self.comparison.active();
        if busy {
            ui.label(small("Unload the current model in Chat before switching."));
        }
        let filter = state.filter.trim().to_lowercase();
        let mut picked = None;
        let mut remove = None;
        let mut found = false;
        for id in choices(&state.library) {
            let item = state.library.get(id);
            let name = title(id, &state.library);
            let detail = item.map_or_else(
                || {
                    if id == glimmer::ID {
                        return "11 GB   ·   Muse Glimmer 1.5   ·   Metal   ·   Rotated KV8   ·   2,048 context".to_owned();
                    }
                    format!(
                        "{} GB   ·   Qwen4-35B-A3B   ·   RotQuant hybrid   ·   Metal",
                        if id == "12gb" { "11.994" } else { "14.998" }
                    )
                },
                description,
            );
            if !format!("{name} {detail}").to_lowercase().contains(&filter) {
                continue;
            }
            found = true;
            ui.push_id(id, |ui| {
                card(ui, |ui| {
                    ui.horizontal(|ui| {
                        row_title(ui, &name, 18., 145.).on_hover_text(&name);
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add_enabled(!busy || id == self.release, Button::new("Open chat"))
                                .clicked()
                            {
                                picked = Some(id.to_owned());
                            }
                        });
                    });
                    ui.label(small(detail));
                    let (plan, col) = estimate(id, &state.library, &self.capacity);
                    if !busy {
                        ui.label(RichText::new(plan).size(13.).color(if col == WHITE {
                            MUTED
                        } else {
                            col
                        }));
                    }
                    if let Some(entry) = item {
                        let path = entry.path.display().to_string();
                        ui.add(Label::new(mono(&path, MUTED)).truncate())
                            .on_hover_text(path);
                        ui.horizontal(|ui| {
                            ui.label(small("llama.cpp   ·   Compatibility checked at load"));
                            let can_forget = state.saving.is_none() && !busy && id != self.release;
                            if ui
                                .add_enabled(can_forget, Button::new("Forget"))
                                .on_hover_text("Remove the library entry. The file stays on disk.")
                                .on_disabled_hover_text("Switch to another model first.")
                                .clicked()
                            {
                                remove = Some(id.to_owned());
                            }
                        });
                    } else {
                        ui.label(small(self.engine.launch_hint(id)));
                    }
                })
            });
        }
        if !found {
            ui.label(small("No models match your search."));
        }
        if let Some(id) = remove {
            state.edit(ui.ctx(), move |library| {
                library.forget(&id)?;
                Ok("Removed from the library. The original file is unchanged.".into())
            });
        } else if let Some(id) = picked {
            self.switch_model(id);
            self.tab = 2;
        }
    }
}
