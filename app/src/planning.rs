//! Studio writes new recipe snapshots. A source recipe is never rewritten in place.
use crate::{engine::Run, style::*};
use eframe::egui::*;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, time::SystemTime};

pub struct Planner {
    last_inspection: Option<Value>,
    initial_controls: Option<Value>,
    enabled: bool,
    gb: f64,
    vram: f64,
    ppl: f64,
    minutes: f64,
    quality: bool,
    method: &'static str,
    kv: &'static str,
    context: u32,
    device: &'static str,
    rotations: u32,
    seed: u32,
    refit: bool,
}

impl Default for Planner {
    fn default() -> Self {
        Self {
            last_inspection: None,
            initial_controls: None,
            enabled: false,
            gb: 0.,
            vram: 0.,
            ppl: 2.,
            minutes: 60.,
            quality: false,
            method: "rtn",
            kv: "auto",
            context: 2048,
            device: "auto",
            rotations: 2,
            seed: 0,
            refit: false,
        }
    }
}

fn select(ui: &mut Ui, id: &str, choice: &mut &'static str, values: &[&'static str]) {
    ComboBox::from_id_salt(id)
        .selected_text(*choice)
        .show_ui(ui, |ui| {
            for &v in values {
                ui.selectable_value(choice, v, v);
            }
        });
}

impl Planner {
    fn control_values(&self) -> Value {
        json!({
            "max_ppl_increase": self.ppl/100., "compute_budget": self.minutes*60.,
            "context_length":self.context, "kv_cache":self.kv, "rotation_trials":self.rotations,
            "seed":self.seed, "method":self.method, "refit":self.refit,
            "target_device":self.device,
            "objective":if self.quality{"quality"}else{"smallest"},
            "max_bytes":(self.gb>0.).then(||(self.gb*1e9).round() as u64),
            "max_vram":(self.vram>0.).then(||(self.vram*1073741824.).round() as u64)
        })
    }

    fn load_controls(&mut self, cfg: &Value) {
        let defaults = Self::default();
        let integer = |key: &str, fallback| {
            cfg[key]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(fallback)
        };
        self.gb = cfg["max_bytes"].as_f64().unwrap_or_default() / 1e9;
        self.vram = cfg["max_vram"].as_f64().unwrap_or_default() / 1073741824.;
        self.ppl = cfg["max_ppl_increase"].as_f64().unwrap_or(0.02) * 100.;
        self.minutes = cfg["compute_budget"].as_f64().unwrap_or(3600.) / 60.;
        self.quality = cfg["objective"] == "quality";
        self.context = integer("context_length", defaults.context);
        self.rotations = integer("rotation_trials", defaults.rotations);
        self.seed = integer("seed", defaults.seed);
        self.refit = cfg["refit"] == true;
        self.method = if cfg["method"] == "gptq" {
            "gptq"
        } else {
            "rtn"
        };
        self.kv = match cfg["kv_cache"].as_str() {
            Some("fp16") => "fp16",
            Some("k4v4") => "k4v4",
            Some("adaptive") => "adaptive",
            _ => defaults.kv,
        };
        self.device = match cfg["target_device"].as_str() {
            Some("cpu") => "cpu",
            Some("cuda") => "cuda",
            Some("mps") => "mps",
            _ => defaults.device,
        };
        // Compare against the displayed values so editing one field never
        // rounds or replaces any untouched settings in the original recipe.
        self.initial_controls = Some(self.control_values());
    }

    pub fn remember_inspection(&mut self, input: Value) {
        self.last_inspection = Some(input);
    }

    pub fn estimate(&self, input: &Value, report: &Value) -> Option<String> {
        if self.last_inspection.as_ref() != Some(input) || report["status"] != "planned" {
            return None;
        }
        // The SDK summary and a full plan report expose the same estimates at different levels.
        let plan = report
            .get("plan")
            .filter(|v| v.is_object())
            .unwrap_or(report);
        let mut estimates = Vec::new();
        for (key, name) in [
            ("minimum_tensor_bytes", "weights"),
            ("minimum_serving_bytes", "to serve"),
        ] {
            if let Some(bytes) = plan[key].as_u64() {
                let size = if bytes < 10_000_000 {
                    crate::results::size(bytes)
                } else {
                    format!("{:.2} GB", bytes as f64 / 1e9)
                };
                estimates.push(format!("{size} {name}"));
            }
        }
        if plan["budget_conflicts"]
            .as_array()
            .is_some_and(|v| !v.is_empty())
        {
            estimates.push("Review budget conflicts in Results".into());
        }
        let mut lines = Vec::new();
        if !estimates.is_empty() {
            lines.push(format!("Estimated minimum   {}", estimates.join("   ·   ")));
        }
        if let Some(note) = cache_note(plan) {
            lines.push(note);
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    pub fn targets(meta: &Value) -> String {
        // Keep the omitted values in sync with CompressionConfig in rotquant/auto.py.
        let settings = &meta["settings"];
        let ppl = settings["max_ppl_increase"].as_f64().unwrap_or(0.02);
        let seconds = settings["compute_budget"].as_f64().unwrap_or(3600.);
        let duration = if seconds.fract() == 0. && seconds % 60. == 0. {
            format!("{} min", seconds / 60.)
        } else {
            format!("{seconds} s")
        };
        let size = settings["max_bytes"]
            .as_u64()
            .map(|n| format!("{} GB limit   ·   ", n as f64 / 1e9))
            .unwrap_or_default();
        let goal = if settings["objective"] == "quality" {
            "Best quality"
        } else {
            "Smallest file"
        };
        let vram = settings["max_vram"]
            .as_u64()
            .map(|n| format!("{} GiB VRAM   ·   ", n as f64 / 1_073_741_824.))
            .unwrap_or_default();
        let percent = format!("{:.6}", ppl * 100.);
        format!(
            "{goal}   ·   {size}{vram}Max +{}% PPL   ·   {duration} total",
            percent.trim_end_matches('0').trim_end_matches('.')
        )
    }

    pub fn controls(&mut self, ui: &mut Ui, run: &mut Run, c: Color32) {
        let recipe = if !self.enabled {
            let Ok(meta) = self.snapshot(run, &expand(&crate::root(), run.recipe.trim())) else {
                ui.add_enabled(
                    false,
                    Checkbox::new(&mut self.enabled, "Override recipe targets"),
                );
                return;
            };
            ui.label(bold(
                format!("Recipe   ·   {}", Self::targets(&meta)),
                14.,
                c,
            ));
            Some(meta)
        } else {
            None
        };
        ui.label(small("Perplexity (PPL) measures how well the model predicts text. Lower is better. The limit is relative to the original model."));
        if ui
            .checkbox(&mut self.enabled, "Override recipe targets")
            .changed()
            && let Some(meta) = recipe
        {
            self.load_controls(&meta["settings"]);
        }
        if !self.enabled {
            return;
        }
        ui.scope(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(bold("Goal", 15., c));
                ui.selectable_value(&mut self.quality, false, "Smallest file");
                ui.selectable_value(&mut self.quality, true, "Best quality within limit");
            });
            Grid::new("targets")
                .num_columns(2)
                .spacing([12., 8.])
                .show(ui, |ui| {
                    ui.label("File limit");
                    ui.add(
                        DragValue::new(&mut self.gb)
                            .range(0.0..=10000.)
                            .clamp_existing_to_range(false)
                            .speed(0.05)
                            .suffix(" GB"),
                    );
                    ui.end_row();
                    ui.label("Perplexity increase");
                    ui.add(
                        DragValue::new(&mut self.ppl)
                            .range(0.000001..=100.)
                            .clamp_existing_to_range(false)
                            .max_decimals(6)
                            .speed(0.05)
                            .suffix(" %"),
                    );
                    ui.end_row();
                    ui.label("VRAM limit");
                    ui.add(
                        DragValue::new(&mut self.vram)
                            .range(0.0..=1024.)
                            .clamp_existing_to_range(false)
                            .speed(0.5)
                            .suffix(" GiB"),
                    );
                    ui.end_row();
                    ui.label("Time budget");
                    ui.add(
                        DragValue::new(&mut self.minutes)
                            .range(1.0..=10080.)
                            .clamp_existing_to_range(false)
                            .max_decimals(3)
                            .speed(1.)
                            .suffix(" min"),
                    );
                    ui.end_row();
                });
            ui.label(small("Zero removes the file or VRAM limit."));
            ui.collapsing("Advanced settings", |ui| {
                Grid::new("advanced-targets")
                    .num_columns(2)
                    .spacing([12., 8.])
                    .show(ui, |ui| {
                        ui.label("Context tokens");
                        ui.add(
                            DragValue::new(&mut self.context)
                                .range(8..=1048576)
                                .clamp_existing_to_range(false)
                                .speed(256.),
                        );
                        ui.end_row();
                        ui.label("KV cache");
                        select(
                            ui,
                            "cache",
                            &mut self.kv,
                            &["auto", "fp16", "k4v4", "adaptive"],
                        );
                        ui.end_row();
                        ui.label("Method");
                        select(ui, "method", &mut self.method, &["rtn", "gptq"]);
                        ui.end_row();
                        ui.label("Device");
                        if run.colab.enabled {
                            ui.label("CUDA");
                        } else {
                            select(
                                ui,
                                "device",
                                &mut self.device,
                                &["auto", "mps", "cpu", "cuda"],
                            )
                        }
                        ui.end_row();
                        ui.label("Rotation trials");
                        ui.add(
                            DragValue::new(&mut self.rotations)
                                .range(1..=128)
                                .clamp_existing_to_range(false),
                        );
                        ui.end_row();
                        ui.label("Seed");
                        ui.add(DragValue::new(&mut self.seed));
                        ui.end_row();
                    });
                ui.checkbox(&mut self.refit, "Refit centroids");
                ui.label(small(
                    "Keep Auto for device and KV cache unless you know the model's attention path.",
                ));
            });
            if self.quality && self.gb <= 0. {
                ui.colored_label(ERROR, "Set a positive file limit for a quality search.");
            }
        });
    }

    /// Check only local metadata. The SDK verifies weight contents, tokenizer and
    /// document independence. No inputs are uploaded or reserved by a preview.
    pub(crate) fn inspection(&self, run: &Run, root: &Path) -> Result<Value, String> {
        let cloud = &run.colab;
        if cloud.enabled {
            if cloud.new_gpu.is_none() {
                cloud.existing_session()?;
            }
            cloud.volume_path()?;
        }
        let mut raw = self.snapshot(run, &expand(root, run.recipe.trim()))?;
        let model = raw["model"]
            .as_str()
            .filter(|m| !m.trim().is_empty())
            .ok_or("Choose a recipe that specifies a model.")?
            .to_owned();
        if raw["smoke"] == true {
            return Err(
                "Choose CPU check for your own small model, or select a study recipe.".into(),
            );
        }
        // study.py starts each tier at its scalar width, including RQ1.
        // CompressionConfig adds a separate ternary alternative for joint runs.
        let mut widths = Vec::new();
        for tier in &run.tiers {
            let width = match tier.as_str() {
                "RQ1" => 1,
                "RQ2" => 2,
                "RQ3" => 3,
                "RQ4" => 4,
                "RQ5" => 5,
                "RQ6" => 6,
                "RQ8" => 8,
                _ => return Err("Choose a supported precision tier.".into()),
            };
            if widths.contains(&width) {
                return Err("Choose distinct precision tiers.".into());
            }
            widths.push(width);
        }
        if widths.is_empty() {
            return Err("Choose at least one precision tier in step 4.".into());
        }
        raw["settings"]["bits"] = json!(widths);
        if cloud.enabled {
            raw["settings"]["target_device"] = json!("cuda");
        }
        if run.volume_model_path()?.is_none() {
            let explicit = !run.model.trim().is_empty();
            let source = if explicit { run.model.trim() } else { &model };
            let path = expand(root, source);
            let local = Path::new(source).is_absolute()
                || source.starts_with("~/")
                || source.starts_with("./")
                || source.starts_with("../")
                || path.is_dir()
                || (explicit && !cloud.enabled);
            if local {
                if !path.join("config.json").is_file() {
                    return Err("Choose a local Transformers folder containing config.json.".into());
                }
                if cloud.enabled && !cloud.upload_model {
                    return Err("Enable model upload or choose a Hub ID for Colab.".into());
                }
                if cloud.enabled
                    && (path.is_symlink()
                        || path.join("config.json").is_symlink()
                        || path.join("model.safetensors.index.json").is_symlink())
                {
                    return Err("Colab uploads need a model folder without symbolic links. Use a Hub ID or a local copy.".into());
                }
                raw["model"] = json!(path);
            } else {
                let parts = source.split('/').collect::<Vec<_>>();
                if parts.len() > 2
                    || (cloud.enabled && parts.len() != 2)
                    || parts.iter().any(|s| {
                        s.is_empty()
                            || !s
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                    })
                {
                    return Err(
                        "Choose a model folder or a Hub ID such as Qwen/Qwen2.5-0.5B.".into(),
                    );
                }
                if cloud.enabled && cloud.upload_model {
                    return Err("Turn off local upload for a Hub source.".into());
                }
                raw["model"] = json!(source);
            }
            if explicit && (!cloud.enabled || model != source) {
                raw.as_object_mut().unwrap().remove("revision");
            }
            if cloud.enabled && explicit && !local {
                raw.as_object_mut().unwrap().remove("data");
            }
            raw["offline"] = json!(if cloud.enabled {
                cloud.offline || (local && raw["offline"] == true)
            } else {
                run.offline || raw["offline"] == true
            });
        }
        if cloud.enabled
            && (!raw["settings"]["prior_checkpoint"].is_null()
                || !raw["settings"]["reuse_text"].is_null())
        {
            return Err(
                "Choose a standalone recipe for Colab without a prior checkpoint or reused text."
                    .into(),
            );
        }
        for (key, value) in [
            ("output_root", &run.output_root),
            ("holdout_ledger", &run.holdout_ledger),
            ("cache_dir", &run.cache_dir),
        ] {
            if !value.trim().is_empty() && !(cloud.enabled && key == "cache_dir") {
                raw[key] = json!(expand(root, value.trim()));
            }
            if let Some(path) = raw[key].as_str() {
                let path = expand(root, path);
                if path.exists()
                    && (if key == "holdout_ledger" {
                        !path.is_file()
                    } else {
                        !path.is_dir()
                    })
                {
                    return Err(format!("Check the {key} path in Storage and network."));
                }
            }
        }
        Ok(raw)
    }

    pub(crate) fn readiness(&self, run: &Run, root: &Path) -> Result<Value, String> {
        let mut raw = self.inspection(run, root)?;
        if raw["plan_only"] == true
            || raw["regression_only"] == true
            || !raw["settings"]["reuse_text"].is_null()
        {
            return Err("Choose a searchable recipe for a full study.".into());
        }
        let remote = run.colab.enabled;
        run.check_volume_model(true)?;
        if let Some(model) = raw["model"]
            .as_str()
            .filter(|_| run.colab.volume_model.is_none())
        {
            let path = Path::new(model);
            if path.is_absolute() {
                crate::sources::study_weights(path, remote, false)?;
            }
        }
        if !run.data.trim().is_empty() {
            raw["data"] = json!(expand(root, run.data.trim()));
        }
        if let Some(data) = raw["data"].as_str() {
            let path = expand(root, data);
            if !corpus(&path, remote) {
                return Err("Select a nonempty development file (.jsonl or .txt).".into());
            }
        } else if raw["offline"] == true {
            return Err("Offline studies need a development .jsonl or .txt file.".into());
        }
        if !(1..=32).contains(&run.rounds) {
            return Err("Choose 1 to 32 rounds per tier.".into());
        }
        raw.as_object_mut().unwrap().remove("holdout_data");
        if run.confirm {
            if run.holdout_data.trim().is_empty() {
                return Err("Choose fresh confirmation batches or turn off confirmation.".into());
            }
            let path = expand(root, run.holdout_data.trim());
            if remote && path.is_symlink() {
                return Err("Choose a confirmation path without symbolic links for Colab.".into());
            }
            if let Some(data) = raw["data"].as_str() {
                let dev = expand(root, data)
                    .canonicalize()
                    .map_err(|_| "Check the development file path.")?;
                let fresh = path
                    .canonicalize()
                    .map_err(|_| "Choose an existing confirmation folder or file.")?;
                if dev == fresh || dev.parent() == Some(&fresh) {
                    return Err("Use separate development and confirmation files. Keep the development file outside the confirmation folder.".into());
                }
            }
            if path.is_dir() {
                let mut count = 0;
                for entry in
                    fs::read_dir(&path).map_err(|_| "Unable to read the confirmation folder.")?
                {
                    let file = entry
                        .map_err(|_| "Unable to read a confirmation file.")?
                        .path();
                    if !corpus_name(&file) || (!remote && !file.is_file()) {
                        continue;
                    }
                    // Colab bundles every visible batch, including extras after
                    // the number of requested tiers. Check metadata only.
                    if !corpus(&file, remote) {
                        return Err(format!(
                            "Check the confirmation file {}. Choose nonempty files without links for Colab.",
                            file.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                    count += 1;
                }
                if count < run.tiers.len() {
                    return Err("Provide one unused .jsonl or .txt batch per selected tier.".into());
                }
            } else if run.tiers.len() != 1 || !corpus(&path, remote) {
                return Err("Choose a fresh batch folder, or one file for a single tier.".into());
            }
            raw["holdout_data"] = json!(path);
        }
        Ok(raw)
    }

    pub(crate) fn snapshot(&self, run: &Run, source: &Path) -> Result<Value, String> {
        if self.enabled && self.quality && self.gb <= 0. {
            return Err("A quality search requires a positive file limit.".into());
        }
        let meta = fs::metadata(source).map_err(|_| "Choose a recipe in Optimise.")?;
        if !meta.is_file() || meta.len() > 1024 * 1024 {
            return Err("Select a recipe JSON file of at most 1 MiB.".into());
        }
        let file = fs::File::open(source).map_err(|e| e.to_string())?;
        let mut raw: Value = serde_json::from_reader(file).map_err(|e| e.to_string())?;
        if raw["format"] != "rotquant-recipe-v1" {
            return Err("Select a dense optimiser recipe.".into());
        }
        if let Some(model) = run.volume_model_path()? {
            // Freeze the operator's actual choice. A recipe's original
            // revision and data belong to the replaced model.
            let fields = raw.as_object_mut().unwrap();
            fields.insert("model".into(), json!(model));
            fields.insert("offline".into(), json!(true));
            for key in ["data", "holdout_data", "revision"] {
                fields.remove(key);
            }
        }
        let base = source.parent().ok_or("Invalid recipe location")?;
        if raw.get("output_root").is_none() {
            // Snapshotting moves the recipe. Keep the SDK's default results
            // directory relative to the original recipe.
            raw["output_root"] = json!("runs");
        }
        for k in [
            "model",
            "data",
            "holdout_data",
            "holdout_ledger",
            "output_root",
            "cache_dir",
        ] {
            if let Some(p) = raw[k].as_str()
                && (k != "model" || p.starts_with("./") || p.starts_with("../"))
                && !p.starts_with("~/")
            {
                raw[k] = json!(base.join(p));
            }
        }
        if raw["settings"].is_null() {
            raw["settings"] = json!({})
        }
        let cfg = raw["settings"]
            .as_object_mut()
            .ok_or("Expected recipe settings")?;
        for key in ["prior_checkpoint", "reuse_text"] {
            if let Some(p) = cfg.get(key).and_then(Value::as_str)
                && !p.starts_with("~/")
            {
                cfg.insert(key.into(), json!(base.join(p)));
            }
        }
        if self.enabled {
            for (key, value) in self.control_values().as_object().unwrap() {
                if self
                    .initial_controls
                    .as_ref()
                    .is_none_or(|initial| initial[key] != *value)
                {
                    cfg.insert(key.clone(), value.clone());
                }
            }
        }
        if cfg
            .get("max_ppl_increase")
            .is_some_and(|v| !v.as_f64().is_some_and(|p| p > 0.))
        {
            return Err("Set a positive perplexity increase limit.".into());
        }
        Ok(raw)
    }

    pub fn prepare_inspection(&self, run: &Run, root: &Path) -> Result<Run, String> {
        let mut raw = self.inspection(run, root)?;
        let fields = raw.as_object_mut().unwrap();
        fields.remove("data");
        fields.remove("holdout_data");
        fields.insert("plan_only".into(), json!(true));
        let mut prepared = Self::store(run, root, &raw)?;
        prepared.data.clear();
        prepared.holdout_data.clear();
        prepared.confirm = false;
        Ok(prepared)
    }

    pub fn prepare(&self, run: &Run, root: &Path) -> Result<Run, String> {
        let path = expand(root, run.recipe.trim());
        let raw = self.snapshot(run, &path)?;
        let mounted = run.volume_model_path()?.is_some();
        if !mounted {
            Self::check_launch(run, root, &raw)?;
        }
        if !self.enabled && !mounted {
            return Ok(Run {
                recipe: path.display().to_string(),
                ..run.clone()
            });
        }
        Self::store(run, root, &raw)
    }

    pub fn assignment(&self, run: &Run, root: &Path) -> Result<Run, String> {
        let raw = self.snapshot(run, &expand(root, run.recipe.trim()))?;
        if raw["smoke"] == true || raw["plan_only"] == true || raw["regression_only"] == true {
            return Err("Select a searchable recipe in Optimise.".into());
        }
        if run.volume_model_path()?.is_some() {
            run.check_volume_model(true)?;
        } else {
            Self::check_launch(run, root, &raw)?;
        }
        Self::store(run, root, &raw)
    }

    fn check_launch(run: &Run, root: &Path, raw: &Value) -> Result<(), String> {
        let model = if run.model.trim().is_empty() {
            raw["model"].as_str().unwrap_or_default()
        } else {
            run.model.trim()
        };
        let local = Path::new(model).is_absolute()
            || model.starts_with("~/")
            || model.starts_with("./")
            || model.starts_with("../")
            || (!run.model.trim().is_empty() && (!run.colab.enabled || root.join(model).is_dir()));
        if model.is_empty() || local && !expand(root, model).is_dir() {
            return Err("Choose an existing model folder in Optimise.".into());
        }
        if local && run.colab.enabled && !run.colab.upload_model {
            return Err("Enable local model upload in Optimise before sending to Colab.".into());
        }
        if local {
            crate::sources::study_weights(&expand(root, model), run.colab.enabled, true)?;
        }
        Ok(())
    }

    pub fn limits(&self) -> String {
        if !self.enabled {
            return "Recipe targets".into();
        }
        let size = if self.gb > 0. {
            format!("{} GB", self.gb)
        } else {
            "No size cap".into()
        };
        format!("{size} · +{}% PPL · {} min total", self.ppl, self.minutes)
    }

    fn store(run: &Run, root: &Path, raw: &Value) -> Result<Run, String> {
        let mut prepared = run.clone();
        let dir = root.join("runs/studio-recipes");
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let id = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let dest = dir.join(format!("recipe-{id}.json"));
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&dest)
            .map_err(|e| e.to_string())?;
        file.write_all(serde_json::to_string_pretty(&raw).unwrap().as_bytes())
            .map_err(|e| e.to_string())?;
        prepared.recipe = dest.display().to_string();
        Ok(prepared)
    }
}

pub(crate) fn check_weights(path: &Path) -> Result<(), String> {
    crate::sources::study_weights(path, false, false)
}

fn text_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("jsonl") || s.eq_ignore_ascii_case("txt"))
}

fn corpus_name(path: &Path) -> bool {
    text_extension(path)
        && !path
            .file_name()
            .is_some_and(|f| f.to_string_lossy().starts_with('.'))
}

fn corpus(path: &Path, portable: bool) -> bool {
    (if portable {
        !path.is_symlink() && corpus_name(path)
    } else {
        text_extension(path)
    }) && path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

pub(crate) fn expand(root: &Path, path: &str) -> std::path::PathBuf {
    if let Some(suffix) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return Path::new(&home).join(suffix);
    }
    root.join(path)
}

fn cache_note(plan: &Value) -> Option<String> {
    let cache = &plan["runtime"];
    if cache["capacity_known"] != false {
        return None;
    }
    let reason = cache["reason"].as_str()?.trim();
    if let Some(limit) = reason
        .strip_prefix("context_length exceeds the configured ")
        .and_then(|s| s.strip_suffix(" positions"))
        .and_then(|s| s.parse::<u32>().ok())
    {
        return Some(format!(
            "KV estimate unavailable. Reduce Context tokens to {limit} or fewer in Targets → Override recipe targets → Advanced settings."
        ));
    }
    Some(format!("KV estimate unavailable. {reason}"))
}

pub fn plan(ui: &mut Ui, value: &Value, c: Color32) {
    let p = &value["plan"];
    ui.label(bold(
        p["architecture"].as_str().unwrap_or("Model plan"),
        20.,
        WHITE,
    ));
    ui.label(small(
        "Estimates from the requested configuration. Inspect the measurements after compression.",
    ));
    card(ui, |ui| {
        let bytes = |v: &Value| {
            v.as_u64()
                .map(crate::results::size)
                .unwrap_or_else(|| "Unavailable".into())
        };
        let source = if p["source_bytes"].is_u64() {
            ("Source weights", "source_bytes")
        } else {
            ("Dense weights (estimate)", "dense_bytes")
        };
        for (label, key) in [
            source,
            ("Minimum memory to serve", "minimum_serving_bytes"),
            ("Minimum disk space", "estimate_min_disk_bytes"),
        ] {
            ui.horizontal(|ui| {
                ui.label(small(label));
                ui.label(bold(bytes(&p[key]), 15., c));
            });
        }
        ui.separator();
        Grid::new("projection").spacing([35., 9.]).show(ui, |ui| {
            for label in [
                "Bits per weight",
                "Model tensors",
                "With KV cache and workspace",
            ] {
                ui.label(small(label));
            }
            ui.end_row();
            if let Some(rows) = p["per_bit"].as_object() {
                for (bits, row) in rows {
                    ui.label(bits);
                    ui.label(bytes(&row["tensor_bytes"]));
                    ui.label(bytes(&row["tensor_cache_workspace_bytes"]));
                    ui.end_row();
                }
            }
        });
        if let Some(note) = cache_note(p) {
            ui.label(small(note));
        }
        if let Some(notes) = p["budget_conflicts"].as_array() {
            for note in notes {
                if let Some(message) = note.as_str() {
                    ui.colored_label(ERROR, message);
                } else {
                    ui.colored_label(ERROR, note.to_string());
                }
            }
        }
    });
    ui.label(small("The KV cache stores context for generation. These estimates exclude file headers and temporary allocations. Measure peak memory before deployment."));
    ui.collapsing("Full plan", |ui| {
        ui.monospace(serde_json::to_string_pretty(value).unwrap());
    });
}

#[test]
fn mounted_assignment_freezes_its_own_source_and_requires_explicit_data() {
    let dir = std::env::temp_dir().join(format!(
        "rotquant-frozen-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let recipe = dir.join("local.json");
    fs::write(&recipe, json!({"format":"rotquant-recipe-v1","model":"./missing","data":"./wrong.jsonl","revision":"old","holdout_data":"./hidden.jsonl"}).to_string()).unwrap();
    let mut run = Run {
        recipe: "local.json".into(),
        ..Default::default()
    };
    run.colab.enabled = true;
    run.colab.session = "session".into();
    run.colab.volume = crate::engine::Volume::Custom("/mnt/team/results".into());
    run.colab.volume_model = Some("chosen".into());
    let planner = Planner::default();
    assert!(planner.prepare(&run, &dir).is_ok());
    assert!(planner.assignment(&run, &dir).is_err());
    run.data = "selected.jsonl".into();
    let assigned = planner.assignment(&run, &dir).unwrap();
    let frozen: Value = serde_json::from_slice(&fs::read(assigned.recipe).unwrap()).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(frozen["model"], "/mnt/team/results/models/chosen");
    assert_eq!(frozen["offline"], true);
    assert_eq!(assigned.data, "selected.jsonl");
    for key in ["data", "holdout_data", "revision"] {
        assert!(frozen.get(key).is_none());
    }
}

#[test]
fn snapshot_converts_units_and_preserves_paths() {
    let p = Planner {
        enabled: true,
        gb: 2.65,
        vram: 16.,
        quality: true,
        ..Default::default()
    };
    let file = crate::root().join("recipes/local-dense.json");
    let raw = p.snapshot(&Run::default(), &file).unwrap();
    assert_eq!(raw["settings"]["max_bytes"], 2_650_000_000_u64);
    assert_eq!(raw["settings"]["max_vram"], 16_u64 << 30);
    assert_eq!(raw["settings"]["max_ppl_increase"], 0.02);
    assert!(Path::new(raw["data"].as_str().unwrap()).is_absolute());
}

#[test]
fn inspection_uses_the_selected_scalar_widths_without_loading_study_inputs() {
    let root = std::env::temp_dir().join(format!(
        "rq-inspection-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(root.join("model")).unwrap();
    fs::write(root.join("model/config.json"), "{}").unwrap();
    let file = root.join("recipe.json");
    let original = fs::read(crate::root().join("recipes/local-dense.json")).unwrap();
    fs::write(&file, &original).unwrap();
    let mut run = Run {
        recipe: "recipe.json".into(),
        model: "model".into(),
        tiers: vec!["RQ1".into(), "RQ4".into()],
        data: "missing.jsonl".into(),
        confirm: true,
        holdout_data: "unopened.jsonl".into(),
        ..Default::default()
    };
    let mut planner = Planner::default();
    let input = planner.inspection(&run, &root).unwrap();
    planner.remember_inspection(input.clone());
    let report = json!({"status":"planned", "minimum_tensor_bytes":1024});
    assert!(planner.estimate(&input, &report).is_some());
    let prepared = planner.prepare_inspection(&run, &root).unwrap();
    let plan: Value = serde_json::from_slice(&fs::read(prepared.recipe).unwrap()).unwrap();
    assert_eq!(plan["settings"]["bits"], json!([1, 4]));
    assert_eq!(plan["plan_only"], true);
    assert!(!prepared.confirm && prepared.data.is_empty() && prepared.holdout_data.is_empty());
    assert!(plan.get("data").is_none() && plan.get("holdout_data").is_none());
    assert!(planner.readiness(&run, &root).is_err());
    assert_eq!(fs::read(&file).unwrap(), original);
    run.tiers = vec!["RQ8".into()];
    let changed = planner.inspection(&run, &root).unwrap();
    assert!(planner.estimate(&changed, &report).is_none());
    run.tiers = vec!["RQ7".into()];
    assert!(planner.prepare_inspection(&run, &root).is_err());
    run.tiers = vec!["RQ2".into(), "RQ2".into()];
    assert!(planner.prepare_inspection(&run, &root).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn qwen_targets_and_joint_mode_survive_enabling_override() {
    let root = crate::root();
    let mut run = Run {
        recipe: "recipes/qwen35-4b.json".into(),
        tiers: vec!["RQ1".into()],
        ..Default::default()
    };
    let file = root.join(&run.recipe);
    let mut planner = Planner::default();
    let original = planner.snapshot(&run, &file).unwrap();
    planner.load_controls(&original["settings"]);
    planner.enabled = true;
    assert!(planner.quality);
    assert_eq!(
        (planner.gb, planner.minutes, planner.context),
        (2.75, 120., 32768)
    );
    assert_eq!(planner.snapshot(&run, &file).unwrap(), original);
    planner.gb = 2.65;
    let mut expected = original;
    expected["settings"]["max_bytes"] = json!(2_650_000_000_u64);
    assert_eq!(planner.snapshot(&run, &file).unwrap(), expected);
    run.colab.enabled = true;
    run.colab.session = "session".into();
    let inspected = planner.inspection(&run, &root).unwrap();
    assert_eq!(inspected["settings"]["bits"], json!([1]));
    assert_eq!(inspected["settings"]["joint"], true);
    assert_eq!(inspected["settings"]["target_device"], "cuda");
    planner.ppl = 0.;
    assert!(
        planner
            .inspection(&run, &root)
            .unwrap_err()
            .contains("positive")
    );
}

#[test]
fn missing_shards_block_study_and_assignment_before_staging() {
    let root = std::env::temp_dir().join(format!(
        "rq-shards-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let model = root.join("source");
    fs::create_dir_all(&model).unwrap();
    for name in ["config.json", "tokenizer.json"] {
        fs::write(model.join(name), "{}").unwrap();
    }
    fs::write(
        model.join("model.safetensors.index.json"),
        r#"{"weight_map":{"projection":"missing.safetensors"}}"#,
    )
    .unwrap();
    fs::write(
        root.join("recipe.json"),
        r#"{"format":"rotquant-recipe-v1","model":"./source"}"#,
    )
    .unwrap();
    let mut run = Run {
        recipe: "recipe.json".into(),
        tiers: vec!["RQ4".into()],
        rounds: 1,
        ..Default::default()
    };
    let planner = Planner::default();
    for remote in [false, true] {
        run.colab.enabled = remote;
        run.colab.upload_model = remote;
        run.colab.session = "existing".into();
        assert!(planner.inspection(&run, &root).is_ok());
        assert!(
            planner
                .readiness(&run, &root)
                .unwrap_err()
                .contains("missing.safetensors")
        );
        assert!(
            planner
                .prepare(&run, &root)
                .err()
                .unwrap()
                .contains("missing.safetensors")
        );
        assert!(
            planner
                .assignment(&run, &root)
                .err()
                .unwrap()
                .contains("missing.safetensors")
        );
        assert!(!root.join("runs").exists());
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(model.join("config.json"), model.join("missing.safetensors"))
            .unwrap();
        assert!(
            planner
                .prepare(&run, &root)
                .err()
                .unwrap()
                .contains("linked shard")
        );
        assert!(
            planner
                .assignment(&run, &root)
                .err()
                .unwrap()
                .contains("linked shard")
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn advanced_recipe_values_are_loaded_before_customisation() {
    let mut planner = Planner::default();
    planner.load_controls(&json!({
        "compute_budget":90, "max_ppl_increase":0.015, "context_length":128,
        "rotation_trials":7,"max_vram": 3_u64 << 30, "seed": 7, "refit":true,
        "method":"gptq", "kv_cache":"fp16", "target_device":"cpu"
    }));
    assert_eq!((planner.ppl, planner.minutes, planner.vram), (1.5, 1.5, 3.));
    assert_eq!(
        (planner.context, planner.rotations, planner.seed),
        (128, 7, 7)
    );
    assert_eq!(
        (planner.method, planner.kv, planner.device),
        ("gptq", "fp16", "cpu")
    );
    assert!(planner.refit);
}

#[test]
fn agent_uses_original_budget_when_custom_targets_are_off() {
    let raw = Planner::default()
        .snapshot(
            &Run::default(),
            &crate::root().join("recipes/qwen35-4b.json"),
        )
        .unwrap();
    assert_eq!(raw["settings"]["max_bytes"], 2_750_000_000_u64);
    assert_eq!(raw["settings"]["compute_budget"], 7200);
    assert_eq!(raw["model"], "unsloth/Qwen3.5-4B");
    assert_eq!(
        Planner::targets(&raw),
        "Best quality   ·   2.75 GB limit   ·   Max +2% PPL   ·   120 min total"
    );
    assert_eq!(
        Planner::targets(&json!({})),
        "Smallest file   ·   Max +2% PPL   ·   60 min total"
    );
}

#[test]
fn inspection_summary_is_only_for_the_current_recipe_and_inputs() {
    let mut planner = Planner::default();
    let input = json!({"model":"owner/test", "settings":{"context_length":128}});
    let report = json!({"status":"planned", "minimum_tensor_bytes":1_250_000_000, "minimum_serving_bytes":1_800_000_000});
    assert!(planner.estimate(&input, &report).is_none());
    planner.remember_inspection(input.clone());
    let summary = planner.estimate(&input, &report).unwrap();
    assert!(summary.contains("1.25 GB weights") && summary.contains("1.80 GB to serve"));
    let nested = json!({"status":"planned", "plan":report});
    assert_eq!(planner.estimate(&input, &nested), Some(summary));
    let limited = json!({"status":"planned","plan":{"runtime":{"capacity_known":false,"reason":"context_length exceeds the configured 128 positions"}}});
    assert!(
        planner
            .estimate(&input, &limited)
            .unwrap()
            .contains("128 or fewer")
    );
    assert!(
        cache_note(&json!({"runtime":{"capacity_known":true,"reason":"Explicit cache policy"}}))
            .is_none()
    );
    let mut changed = input.clone();
    changed["settings"]["context_length"] = json!(4096);
    assert!(planner.estimate(&changed, &report).is_none());
    assert!(planner.estimate(&changed, &limited).is_none());
    assert!(
        planner
            .estimate(&input, &json!({"status":"failed"}))
            .is_none()
    );
}
