use super::*;
#[cfg(test)]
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
        run.colab.new_gpu = None;
        run.colab.weights = false;
        run.confirm = false;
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
                    .hint_text("Exact session name, e.g. study-t4")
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

const SMOKE: &str = "recipes/local-smoke.json";
const LOCAL: &str = "recipes/local-dense.json";
const QWEN: &str = "recipes/qwen35-4b.json";

fn demo_run(run: &Run, root: &std::path::Path) -> Result<Run, String> {
    if run.recipe != SMOKE || run.colab.enabled || run.model.trim().is_empty() {
        return Err("Choose your own small Transformers model folder to run the check.".into());
    }
    let path = planning::expand(root, run.model.trim());
    planning::check_weights(&path)?;
    if !root.join(SMOKE).is_file() {
        return Err("The CPU check recipe is missing from this checkout.".into());
    }
    Ok(Run {
        recipe: SMOKE.into(),
        model: path.display().to_string(),
        offline: true,
        ..Default::default()
    })
}

fn step(ui: &mut Ui, step: u8, name: &str, color: Color32) {
    if ui.data(|d| d.get_temp::<u8>(Id::new("optimise-jump"))) == Some(step) {
        let top = ui.next_widget_position() - vec2(0., if step == 1 { 85. } else { 22. });
        ui.scroll_to_rect(Rect::from_min_size(top, vec2(1., 1.)), Some(Align::TOP));
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(bold(format!("{step:02}"), 14., color));
        ui.label(bold(name, 17., WHITE));
    });
}

fn summary_path(ui: &mut Ui, label: &str, value: &str) {
    let name = if std::path::Path::new(value).is_absolute() {
        std::path::Path::new(value)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(value)
    } else {
        value
    };
    ui.add(Label::new(small(format!("{label}   {name}"))).truncate())
        .on_hover_text(value);
}

fn choose_recipe(run: &mut Run, file: &str) {
    if run.recipe == file {
        return;
    }
    run.recipe = file.into();
    run.confirm = false;
    run.holdout_data.clear();
    run.colab.upload_model = false;
    run.colab.weights = false;
    run.offline = file != QWEN;
    if file == SMOKE {
        select_backend(run, false);
        run.colab = Default::default();
    }
    if file == QWEN {
        run.use_volume_model(false);
        run.model.clear();
    }
}

fn source_fields(ui: &mut Ui, run: &mut Run, c: Color32, planner: &mut planning::Planner) {
    let before = run.recipe.clone();
    step(ui, 1, "Choose a model", c);
    ui.horizontal_wrapped(|ui| {
        for (label, path) in [
            ("Local decoder", LOCAL),
            ("Qwen3.5 4B", QWEN),
            ("CPU check · your model", SMOKE),
        ] {
            if ui.selectable_label(run.recipe == path, label).clicked() {
                choose_recipe(run, path);
            }
        }
    });
    if !matches!(run.recipe.as_str(), LOCAL | QWEN | SMOKE) {
        ui.add(Label::new(small(format!("Recipe   {}", run.recipe))).truncate())
            .on_hover_text(&run.recipe);
    }
    ui.collapsing("Use a different recipe",|ui|{
        ui.label(small("Optional. Choose a rotquant-recipe-v1 JSON file to supply the model and search defaults."));
        field(ui,"Recipe JSON",&mut run.recipe,"recipes/local-dense.json",false);
    });
    if run.recipe != before {
        run.colab.upload_model = false;
        run.confirm = false;
        *planner = Default::default();
        if run.recipe == SMOKE {
            select_backend(run, false);
            run.colab = Default::default();
            run.offline = true;
        }
    }
    if run.recipe == SMOKE {
        ui.label(small("Bring a small local model with config.json, safetensors and a tokenizer. The offline CPU check supplies the text and skips the study settings."));
        field(
            ui,
            "Model folder",
            &mut run.model,
            "Required · e.g. /models/tiny-llama",
            true,
        );
        return;
    }
    let remote = run.colab.enabled;
    let mut mounted = remote && run.colab.volume_model.is_some();
    if remote
        && (run.colab.volume != engine::Volume::Runtime || mounted)
        && ui
            .add_enabled(
                mounted || matches!(run.colab.volume_path(), Ok(Some(_))),
                Checkbox::new(&mut mounted, "Use mounted model"),
            )
            .on_disabled_hover_text("Enter the session and choose a mounted folder in step 2.")
            .changed()
    {
        run.use_volume_model(mounted);
    }
    if mounted && let Some(name) = &mut run.colab.volume_model {
        ui.label(small("Enter the folder name inside the volume’s models directory. Colab stages the weights locally and runs offline."));
        ui.add(
            TextEdit::singleline(name)
                .hint_text("e.g. mistral-7b")
                .desired_width(f32::INFINITY)
                .margin(Margin::symmetric(10, 8)),
        );
        if let Ok(Some(path)) = run.volume_model_path() {
            ui.add(Label::new(mono(path, MUTED)).wrap().selectable(true));
        }
        return;
    }
    let default = planner
        .snapshot(run, &planning::expand(&crate::root(), run.recipe.trim()))
        .ok()
        .and_then(|v| v["model"].as_str().map(str::to_string));
    let from_recipe = default.as_deref().filter(|s| {
        !s.is_empty()
            && !s.contains('<')
            && (!std::path::Path::new(s).is_absolute() || std::path::Path::new(s).is_dir())
    });
    if run.recipe == QWEN {
        ui.label(small("Leave blank for the pinned unsloth/Qwen3.5-4B model. This recipe also compresses vision weights. Use Local decoder for other text models."));
    } else if let Some(source) = from_recipe {
        ui.add(
            Label::new(small(format!(
                "Leave blank to use {source} from the recipe."
            )))
            .wrap(),
        );
    } else if remote {
        ui.label(small("Enter a Hugging Face model ID or choose a local Transformers folder to upload. Use source weights, not a GGUF."));
    } else {
        ui.label(small("Required. Pick a Transformers folder with config.json, safetensors and a tokenizer. Use Models for GGUF chat files."));
    }
    let previous = run.model.clone();
    field(
        ui,
        if from_recipe.is_some() {
            "Override model"
        } else {
            "Source model"
        },
        &mut run.model,
        if remote && run.recipe == QWEN {
            "Optional · Qwen3.5 vision checkpoint"
        } else if remote {
            "Hub ID or folder · e.g. Qwen/Qwen2.5-0.5B"
        } else {
            "Local folder · e.g. /models/mistral-7b"
        },
        true,
    );
    if run.model != previous {
        run.colab.upload_model = false;
        run.confirm = false;
    }
    if remote {
        ui.checkbox(
            &mut run.colab.upload_model,
            "Upload this local model to Colab",
        )
        .on_hover_text("Only for model folders on this computer. Leave off for a Hub model.");
    }
}

fn dataset_fields(
    ui: &mut Ui,
    run: &mut Run,
    c: Color32,
    planner: &planning::Planner,
    development: &mut development::Development,
) {
    step(ui, 3, "Provide development text", c);
    let root = crate::root();
    let resolved = planner.inspection(run, &root).ok();
    let default_file = resolved
        .as_ref()
        .and_then(|v| v["data"].as_str())
        .map(|s| planning::expand(&root, s))
        .filter(|p| p.is_file());
    let wiki = resolved
        .as_ref()
        .is_some_and(|v| v["data"].is_null() && v["offline"] == false);
    let hint = if run.colab.volume_model.is_some() {
        "Required for a mounted model. Choose a development file from this computer."
    } else if default_file.is_some() {
        "Optional. Leave blank to use the recipe’s development text."
    } else if wiki && run.colab.enabled && !run.model.trim().is_empty() {
        "A Hub override skips the recipe’s text. Choose your own file or leave blank for WikiText-2."
    } else if wiki {
        "Optional. Leave blank to use WikiText-2 or choose text that reflects your workload."
    } else {
        "For a study, choose text that reflects your workload. Inspect model works without a file."
    };
    ui.label(small(hint));
    field(
        ui,
        "Development",
        &mut run.data,
        "e.g. data/development.jsonl or .txt",
        false,
    );
    if !run.data.trim().is_empty() {
        development.show(ui, &planning::expand(&root, run.data.trim()));
    } else if let Some(file) = default_file {
        summary_path(ui, "Recipe text", &file.to_string_lossy());
        development.show(ui, &file);
    }
    ui.collapsing("What should the file contain?",|ui|{
        ui.label(small("Use at least two distinct documents in UTF-8, with at least two tokens each. Separate plain text documents with blank lines. For JSONL, put one object per line. Omit split for automatic grouping, or include both groups."));
        ui.add(Label::new(mono(r#"{"text":"An example document…","split":"calibration"}
{"text":"A different document…","split":"selection"}"#,WHITE)).wrap().selectable(true));
        ui.label(small("Calibration fits the weights. Selection ranks trials. Keep the final evaluation text separate."));
    });
    ui.checkbox(&mut run.confirm, "Confirm finalists on fresh data");
    if run.confirm {
        let single = run.tiers.len() == 1;
        field(
            ui,
            "Fresh batches",
            &mut run.holdout_data,
            "Folder of unused confirmation files",
            true,
        );
        if single
            && ui.small_button("Choose a single file instead").clicked()
            && let Some(file) = rfd::FileDialog::new()
                .add_filter("Confirmation data", &["jsonl", "txt"])
                .pick_file()
        {
            run.holdout_data = file.display().to_string();
        }
        ui.label(small(format!("Prepare {} unused batch file(s), one per tier. Keep these outside the development file. Studio checks for reuse at confirmation time.", run.tiers.len())));
        if run.colab.enabled {
            ui.label(small(
                "Colab receives every visible .jsonl and .txt file in the selected folder.",
            ));
        }
        ui.collapsing("How do I prepare a batch?", |ui| {
            ui.label(small("Use at least two new documents per file. Include both test and long_test in each JSONL file, or leave out split to let RotQuant choose the longest documents for the long test."));
            ui.label(small("Use long passages of at least 257 tokens for the default 512-token evaluation. The ledger reserves documents even if the run is interrupted."));
        });
    } else {
        ui.label(small(
            "Development only. No confirmation batches will be used.",
        ));
    }
}

fn storage_fields(ui: &mut Ui, run: &mut Run) {
    ui.collapsing("Storage and network", |ui| {
        ui.label(small(
            "Optional. Leave blank for recipe defaults. Each run gets a new results folder.",
        ));
        field(
            ui,
            "Results folder",
            &mut run.output_root,
            "e.g. runs",
            true,
        );
        if !run.colab.enabled {
            field(
                ui,
                "Model cache",
                &mut run.cache_dir,
                "~/.cache/rotquant",
                true,
            );
        }
        field(
            ui,
            "Holdout ledger",
            &mut run.holdout_ledger,
            "Shared .sqlite3 file that prevents reuse",
            false,
        );
        if run.colab.enabled {
            if run.colab.volume_model.is_none() {
                ui.checkbox(&mut run.colab.offline, "Use only cached Hub files on Colab");
            }
        } else {
            ui.checkbox(&mut run.offline, "Force local files only");
            ui.label(small("An offline recipe always stays offline."));
        }
    });
}

pub(super) fn retry_history(messages: &[Value]) -> Option<&[Value]> {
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
    pub fn study_navigation(&mut self, ui: &mut Ui) {
        let mut jump = 0u8;
        if self.engine.active(Kind::Job) && !self.example.preparing {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(if self.running_plan {
                    "Inspecting model"
                } else if self.run.recipe == SMOKE {
                    "Running CPU check"
                } else {
                    "Study in progress"
                });
                if ui.button("View activity").clicked() {
                    self.tab = 3;
                }
            });
        } else if !self.example.preparing && self.run.recipe != SMOKE {
            ui.horizontal_wrapped(|ui| {
                for (i, title) in ["Model", "Compute", "Text", "Targets", "Review"]
                    .iter()
                    .enumerate()
                {
                    if ui.button(format!("{}   {title}", i + 1)).clicked() {
                        jump = (i + 1) as u8;
                    }
                }
            });
        }
        ui.data_mut(|d| d.insert_temp(Id::new("optimise-jump"), jump));
    }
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
                    self.running_plan = false;
                    self.report = Some(report);
                    self.error = None;
                    self.log(format!("Opened {}", p.display()))
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
    fn start(&mut self, plan: bool) {
        let root = crate::root();
        let check = if plan {
            self.planner.inspection(&self.run, &root)
        } else {
            self.planner.readiness(&self.run, &root)
        };
        let input = match check {
            Ok(input) => input,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        let staged = if plan {
            self.planner.prepare_inspection(&self.run, &root)
        } else {
            self.planner.prepare(&self.run, &root)
        };
        let mut prepared = match staged {
            Ok(run) => run,
            Err(error) => {
                self.error = Some(error);
                return;
            }
        };
        if plan || !prepared.confirm {
            prepared.confirm = false;
            prepared.holdout_data.clear();
        }
        if plan {
            prepared.data.clear();
        }
        let r = if plan {
            self.engine.start_plan(&prepared)
        } else {
            self.engine.start_study(&prepared)
        };
        match r {
            Ok(()) => {
                self.running_plan = plan;
                if plan {
                    self.planner.remember_inspection(input);
                }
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
        let c = self.brand.accent();
        let busy = |engine: &Engine| {
            [Kind::Job, Kind::Storage, Kind::Mount]
                .into_iter()
                .any(|kind| engine.active(kind))
        };
        self.example_bar(ui, busy(&self.engine));
        if self.example.preparing {
            return;
        }
        let example = self.example.active();
        ui.add_space(3.);
        ui.add_enabled_ui(!busy(&self.engine), |ui| {
            card(ui, |ui| {
                if example {
                    step(ui, 1, "Choose a model", c);
                    ui.label("Synthetic Llama   ·   1 layer   ·   Untrained").on_hover_text(&self.run.model);
                    ui.label(small("The sample fills in a local Transformers folder with weights, a tokenizer and config.json."));
                } else {
                    source_fields(ui, &mut self.run, c, &mut self.planner);
                }
                if self.run.recipe != SMOKE {
                    let check = self.planner.inspection(&self.run, &crate::root());
                    let location = &self.run.colab;
                    let action = match (location.enabled, location.new_gpu) {
                        (false, _) => "Inspect model".into(),
                        (true, None) => "Inspect on Colab".into(),
                        (true, Some(gpu)) => format!("Request {gpu} and inspect"),
                    };
                    ui.horizontal_wrapped(|ui| {
                        if ui.add_enabled(check.is_ok(), Button::new(action)).clicked() {
                            self.start(true);
                        }
                        ui.label(small(check.err().unwrap_or_else(|| {
                            "Estimate memory from model metadata. No text required.".into()
                        })));
                    });
                }
            });
        });
        let smoke = self.run.recipe == SMOKE;
        if !smoke {
            card(ui, |ui| {
                step(ui, 2, "Choose where to run", c);
                if example {
                    ui.label("Local CPU   ·   Offline");
                    ui.label(small(
                        "This sample runs on your computer. It uses no Colab credits.",
                    ));
                    return;
                }
                ui.add_enabled_ui(!busy(&self.engine),|ui|{
                    ui.horizontal_wrapped(|ui|{
                        let mut remote=self.run.colab.enabled;
                        ui.selectable_value(&mut remote,false,"Local");
                        ui.selectable_value(&mut remote,true,"Google Colab");
                        select_backend(&mut self.run,remote);
                    });
                    if self.run.colab.enabled {
                        colab_controls(ui,&mut self.run.colab);
                        ui.checkbox(&mut self.run.colab.weights,"Download checkpoints with the reports");
                        ui.horizontal_wrapped(|ui|{
                            if ui.small_button("Reconnect").on_hover_text("Open receipt.json for an existing job.").clicked(){
                                self.reconnect(false);
                            }
                            if self.run.colab.new_gpu.is_none() &&
                                ui.add_enabled(self.run.colab.existing_session().is_ok(),Button::new("Restore archive").small())
                                .on_hover_text("Choose the original receipt after mounting the same volume in this session.")
                                .on_disabled_hover_text("Enter the replacement session name and mount the original volume.")
                                .clicked(){ self.reconnect(true); }
                        });
                    } else {
                        ui.label(small("Use this computer. The recipe chooses the device unless you override it."));
                    }
                });
                if self.run.colab.enabled {
                    self.storage
                        .show(ui, &mut self.run.colab, &mut self.engine, c);
                    if self.run.colab.volume != engine::Volume::Runtime {
                        ui.label(small("Keep receipt.json and .volume-key together for recovery. Select a mounted source in step 1."));
                    }
                } else {
                    self.storage = Default::default();
                }
                ui.add_enabled_ui(!busy(&self.engine), |ui| storage_fields(ui, &mut self.run));
            });
            ui.add_enabled_ui(!busy(&self.engine),|ui|{
                let run=&mut self.run;
                card(ui, |ui| {
                    if example {
                        step(ui, 3, "Provide development text", c);
                        ui.label("development.jsonl   ·   4 documents").on_hover_text(&run.data);
                        ui.label(small("Two documents fit the quantiser. The other two compare the resulting models."));
                        ui.collapsing("Show sample text", |ui| {
                            if let Ok(text) = std::fs::File::open(&run.data).and_then(|file| {
                                use std::io::Read;
                                let mut text = String::new();
                                file.take(4096).read_to_string(&mut text)?;
                                Ok(text)
                            }) {
                                ui.add(Label::new(mono(text.trim(), MUTED)).wrap().selectable(true));
                            } else {
                                ui.colored_label(ERROR, "Cannot read the sample text.");
                            }
                        });
                    } else {
                        dataset_fields(ui,run,c,&self.planner,&mut self.development);
                    }
                });
                card(ui,|ui|{
                    step(ui,4,"Set the search range",c);
                    ui.label(small("Start with RQ4. Lower tiers usually produce smaller files but can lose more quality. Select several to compare. RQ1 is experimental."));
                    ui.horizontal_wrapped(|ui|{
                        for tier in TIERS {
                            let on=run.tiers.iter().any(|t|t==tier);
                            let (bg,fg)=if on {(c,BASE)}else{(BORDER,WHITE)};
                            if ui.add(Button::new(bold(tier,14.,fg)).fill(bg).corner_radius(7)).clicked(){
                                toggle(&mut run.tiers,tier);
                            }
                        }
                        if ui.small_button("All").clicked(){run.tiers=TIERS.map(String::from).to_vec();}
                        if ui.small_button("Clear").clicked(){run.tiers.clear();}
                    });
                    ui.horizontal_wrapped(|ui|{
                        ui.label("Rounds per tier");
                        ui.add(DragValue::new(&mut run.rounds).range(1..=32));
                        ui.label(small(format!("Up to {} trials",run.rounds as usize*run.tiers.len())));
                    });
                    ui.label(small("Each round uses earlier results to choose the next experiment."));
                    if example {
                        ui.label(small("The sample compares perplexity on the example text. Lower is better. These scores cannot qualify a release."));
                    } else {
                        self.planner.controls(ui,run,c);
                    }
                });
            });
        }
        let active = self.engine.active(Kind::Job);
        if active {
            let remote = self.engine.remote_job();
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(if remote && self.engine.receipt().is_none() {
                    "Preparing Colab job"
                } else if remote {
                    "Monitoring Colab job"
                } else if self.running_plan {
                    "Inspecting model"
                } else if smoke {
                    "Running CPU check"
                } else {
                    "Study running"
                });
                if ui.button("View log").clicked() {
                    self.tab = 3;
                }
                if ui
                    .add_enabled(
                        !remote || self.engine.receipt().is_some(),
                        Button::new(if remote { "Detach" } else { "Stop" }),
                    )
                    .clicked()
                {
                    self.engine.stop(Kind::Job);
                }
            });
        } else if smoke {
            let demo = demo_run(&self.run, &crate::root());
            if let Err(reason) = &demo {
                ui.label(small(reason));
            }
            if ui
                .add_enabled(
                    demo.is_ok() && !busy(&self.engine),
                    action("Run CPU check", c),
                )
                .clicked()
                && let Ok(run) = demo
            {
                match self.engine.start_smoke(&run) {
                    Ok(()) => {
                        self.running_plan = false;
                        self.report = None;
                        self.error = None;
                        self.log("Checking local inference on synthetic text".into());
                    }
                    Err(e) => self.error = Some(e),
                }
            }
            ui.label(small(
                "Checks the software pipeline only. This does not qualify a compressed model.",
            ));
        } else {
            let root = crate::root();
            let inspect = self.planner.inspection(&self.run, &root);
            let ready = self.planner.readiness(&self.run, &root);
            let allocate = self.run.colab.enabled && self.run.colab.new_gpu.is_some();
            let idle = !busy(&self.engine);
            card(ui, |ui| {
                step(ui, 5, "Review and start", c);
                ui.horizontal_wrapped(|ui| {
                    for (name, ok) in [
                        ("Model & compute", inspect.is_ok()),
                        ("Tiers", !self.run.tiers.is_empty()),
                        ("Study inputs", ready.is_ok()),
                    ] {
                        let state = if ok { "ready" } else { "incomplete" };
                        ui.label(bold(
                            format!("{name} {state}"),
                            13.,
                            if ok { c } else { MUTED },
                        ));
                    }
                });
                match &inspect {
                    Ok(meta) => {
                        summary_path(ui, "Model", meta["model"].as_str().unwrap_or_default());
                        let offline = meta["offline"] == true;
                        ui.label(small(format!(
                            "{}   ·   {}   ·   {}",
                            if self.run.colab.enabled {
                                "Google Colab"
                            } else {
                                "Local"
                            },
                            if offline {
                                "Offline"
                            } else {
                                "Downloads allowed"
                            },
                            planning::Planner::targets(meta),
                        )));
                        if !self.run.tiers.is_empty() {
                            let rounds = self.run.rounds;
                            let unit = if rounds == 1 { "round" } else { "rounds" };
                            ui.label(small(format!(
                                "{}   ·   {rounds} {unit} per tier",
                                self.run.tiers.join(", ")
                            )));
                        }
                        if self.running_plan
                            && let Some(report) = &self.report
                            && let Some(estimate) = self.planner.estimate(meta, report)
                        {
                            ui.label(bold(estimate, 14., c));
                        }
                    }
                    Err(e) => {
                        ui.colored_label(ERROR, e);
                    }
                }
                if let Ok(meta) = &ready {
                    summary_path(
                        ui,
                        "Development",
                        meta["data"].as_str().unwrap_or("WikiText-2"),
                    );
                    if self.run.confirm {
                        summary_path(ui, "Confirmation", &self.run.holdout_data);
                    }
                    ui.label(bold(
                        if self.run.confirm {
                            "Ready for development. The ledger will check confirmation files for reuse."
                        } else {
                            "Ready for a development study"
                        },
                        14.,
                        c,
                    ));
                } else if inspect.is_ok()
                    && let Err(e) = &ready
                {
                    ui.label(small(format!("Ready to inspect. {e}")));
                }
                if !idle {
                    ui.label(small("Wait for the storage operation to finish."));
                }
                ui.horizontal_wrapped(|ui|{
                    if ui.add_enabled(idle&&inspect.is_ok(),Button::new(if allocate{"Request GPU and inspect"}else{"Inspect model"}))
                        .on_hover_text("Estimate coverage and memory from configuration. Skips the dataset and trials.")
                        .clicked(){self.start(true);}
                    if ui.add_enabled(idle&&ready.is_ok(),action(if allocate{"Request GPU and start"}else{"Start study"},c))
                        .clicked(){self.start(false);}
                    if ui.add_enabled(idle,Button::new("Assign to agent"))
                        .on_hover_text("Open Agents to review these settings and choose the agent before it starts.")
                        .clicked(){self.agent.review_study();self.tab=7;}
                });
                ui.label(small("Start study runs these settings directly. Assign to agent opens a review before the agent can start."));
                if allocate {
                    ui.label(small(
                        "Agents can use existing Colab sessions. Choose one in step 2 to delegate.",
                    ));
                }
            });
        }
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

#[cfg(test)]
mod setup_tests {
    use super::*;
    use std::{fs, path::PathBuf, time::SystemTime};
    struct Example(PathBuf);
    impl Example {
        fn new() -> Self {
            let stamp = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root =
                std::env::temp_dir().join(format!("rq-setup-{}-{stamp}", std::process::id()));
            fs::create_dir_all(root.join("recipes")).unwrap();
            fs::create_dir(root.join("model")).unwrap();
            for f in [LOCAL, QWEN, SMOKE] {
                fs::copy(crate::root().join(f), root.join(f)).unwrap();
            }
            fs::write(root.join("model/config.json"), r#"{"model_type":"llama"}"#).unwrap();
            Self(root)
        }
        fn run(&self) -> Run {
            Run {
                recipe: LOCAL.into(),
                model: "model".into(),
                rounds: 3,
                tiers: vec!["RQ4".into()],
                offline: true,
                ..Default::default()
            }
        }
        fn complete(&self) {
            fs::create_dir_all(self.0.join("data")).unwrap();
            fs::write(self.0.join("model/tokenizer.json"), "{}").unwrap();
            fs::write(self.0.join("model/model.safetensors"), "weights").unwrap();
            fs::write(self.0.join("data/development.jsonl"), r#"{"text":"words"}"#).unwrap();
        }
    }
    impl Drop for Example {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn inspecting_skips_weights_and_data_but_study_requires_both() {
        let files = Example::new();
        let planner = planning::Planner::default();
        let mut run = files.run();
        assert!(planner.inspection(&run, &files.0).is_ok());
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("safetensors")
        );
        files.complete();
        let config = planner.readiness(&run, &files.0).unwrap();
        assert!(config.get("holdout_data").is_none());
        assert!(!files.0.join("runs").exists());
        run.data = "missing.jsonl".into();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("development")
        );
        run.data.clear();
        run.tiers.clear();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("tier")
        );
    }

    #[test]
    fn review_checks_extra_uploads_and_development_file_type() {
        let files = Example::new();
        files.complete();
        let planner = planning::Planner::default();
        let mut run = files.run();
        run.data = "model/model.safetensors".into();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("development")
        );
        run.data = "data/development.jsonl".into();
        run.confirm = true;
        run.holdout_data = "batches".into();
        run.colab.enabled = true;
        run.colab.session = "example".into();
        run.colab.upload_model = true;
        let batches = files.0.join("batches");
        fs::create_dir(&batches).unwrap();
        fs::write(batches.join("a.txt"), "batch").unwrap();
        fs::write(batches.join(".hidden.txt"), "").unwrap();
        assert!(planner.readiness(&run, &files.0).is_ok());
        fs::write(batches.join("second.jsonl"), "").unwrap();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("second.jsonl")
        );
    }

    #[test]
    fn confirmation_must_be_explicit_and_distinct() {
        let files = Example::new();
        files.complete();
        let planner = planning::Planner::default();
        let mut run = files.run();
        run.confirm = true;
        assert!(planner.readiness(&run, &files.0).is_err());
        run.holdout_data = "data/development.jsonl".into();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("separate")
        );
        run.holdout_data = "data".into();
        assert!(
            planner
                .readiness(&run, &files.0)
                .unwrap_err()
                .contains("outside")
        );
        run.holdout_data = "batches".into();
        fs::create_dir(files.0.join("batches")).unwrap();
        fs::write(files.0.join("batches/one.jsonl"), "one").unwrap();
        assert!(planner.readiness(&run, &files.0).is_ok());
        run.tiers.push("RQ3".into());
        assert!(planner.readiness(&run, &files.0).is_err());
        fs::write(files.0.join("batches/two.jsonl"), "two").unwrap();
        assert!(planner.readiness(&run, &files.0).is_ok());
    }
    #[test]
    fn colab_requires_an_explicit_source_and_session() {
        let files = Example::new();
        files.complete();
        let p = planning::Planner::default();
        let mut run = files.run();
        select_backend(&mut run, true);
        assert!(
            p.inspection(&run, &files.0)
                .unwrap_err()
                .contains("session")
        );
        run.colab.session = "training".into();
        assert!(p.inspection(&run, &files.0).unwrap_err().contains("upload"));
        run.colab.upload_model = true;
        assert!(p.readiness(&run, &files.0).is_ok());
        choose_recipe(&mut run, QWEN);
        let effective = p.readiness(&run, &files.0).unwrap();
        assert_eq!(effective["model"], "unsloth/Qwen3.5-4B");
        assert!(effective["revision"].is_string());
        assert!(!run.colab.upload_model);
        run.colab.offline = true;
        assert!(
            p.readiness(&run, &files.0)
                .unwrap_err()
                .contains("development")
        );
    }
    #[test]
    fn cpu_demo_ignores_previous_consent_data_and_gpu() {
        let files = Example::new();
        files.complete();
        let mut run = files.run();
        run.colab.enabled = true;
        run.colab.upload_model = true;
        run.colab.new_gpu = Some("A100");
        run.confirm = true;
        run.holdout_data = "hidden.jsonl".into();
        run.data = "development.jsonl".into();
        choose_recipe(&mut run, SMOKE);
        let safe = demo_run(&run, &files.0).unwrap();
        assert!(!safe.colab.enabled && !safe.colab.upload_model && safe.colab.new_gpu.is_none());
        assert!(
            !safe.confirm && safe.offline && safe.data.is_empty() && safe.holdout_data.is_empty()
        );
        assert!(safe.tiers.is_empty());
        assert!(
            planning::Planner::default()
                .readiness(&run, &files.0)
                .is_err()
        );
    }
    #[test]
    fn model_fields_fit_in_compact_view() {
        let ctx = Context::default();
        configure(&ctx);
        let mut run = Run {
            recipe: LOCAL.into(),
            ..Default::default()
        };
        let mut planner = planning::Planner::default();
        let _ = ctx.run(Default::default(), |ctx| {
            CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(520.);
                    card(ui, |ui| source_fields(ui, &mut run, WHITE, &mut planner));
                    card(ui, |ui| {
                        dataset_fields(
                            ui,
                            &mut run,
                            WHITE,
                            &planner,
                            &mut development::Development::default(),
                        )
                    });
                    assert!(ui.min_rect().width() <= 521., "{:?}", ui.min_rect());
                });
            });
        });
    }
}
