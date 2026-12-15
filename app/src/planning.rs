//! Studio writes new recipe snapshots. A source recipe is never rewritten in place.
use crate::{engine::Run, style::*};
use eframe::egui::*;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, time::SystemTime};

pub struct Planner {
    enabled: bool,
    gb: f64,
    vram: f64,
    ppl: f64,
    minutes: u32,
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
            enabled: false,
            gb: 0.,
            vram: 0.,
            ppl: 2.,
            minutes: 60,
            quality: false,
            method: "rtn",
            kv: "auto",
            context: 8192,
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
    pub fn controls(&mut self, ui: &mut Ui, run: &mut Run, c: Color32) {
        ui.horizontal_wrapped(|ui| {
            ui.label(small("Recipe"));
            for (label, file) in [
                ("Dense decoder", "recipes/local-dense.json"),
                ("Qwen3.5 4B", "recipes/qwen35-4b.json"),
            ] {
                if ui.selectable_label(run.recipe == file, label).clicked() {
                    run.recipe = file.into();
                    run.offline = file.contains("local-dense");
                }
            }
            ui.checkbox(&mut self.enabled, "Custom targets");
        });
        if !self.enabled {
            return;
        }
        card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(bold("Targets", 17., c));
                ui.selectable_value(&mut self.quality, false, "Smallest file");
                ui.selectable_value(&mut self.quality, true, "Best quality within budget");
            });
            Grid::new("targets")
                .num_columns(4)
                .spacing([16., 9.])
                .show(ui, |ui| {
                    ui.label("File limit");
                    ui.add(
                        DragValue::new(&mut self.gb)
                            .range(0.0..=10000.)
                            .speed(0.05)
                            .suffix(" GB"),
                    );
                    ui.label("PPL increase");
                    ui.add(
                        DragValue::new(&mut self.ppl)
                            .range(0.0..=100.)
                            .speed(0.05)
                            .suffix(" %"),
                    );
                    ui.end_row();
                    ui.label("VRAM limit");
                    ui.add(
                        DragValue::new(&mut self.vram)
                            .range(0.0..=1024.)
                            .speed(0.5)
                            .suffix(" GiB"),
                    );
                    ui.label("Time budget");
                    ui.add(
                        DragValue::new(&mut self.minutes)
                            .range(1..=10080)
                            .suffix(" min"),
                    );
                    ui.end_row();
                    ui.label("Context");
                    ui.add(
                        DragValue::new(&mut self.context)
                            .range(512..=1048576)
                            .speed(256.),
                    );
                    ui.label("KV policy");
                    select(
                        ui,
                        "cache",
                        &mut self.kv,
                        &["auto", "fp16", "k4v4", "adaptive"],
                    );
                    ui.end_row();
                    ui.label("Method");
                    select(ui, "method", &mut self.method, &["rtn", "gptq"]);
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
                    ui.add(DragValue::new(&mut self.rotations).range(1..=128));
                    ui.label("Seed");
                    ui.add(DragValue::new(&mut self.seed).range(0..=i32::MAX as u32));
                    ui.end_row();
                });
            ui.checkbox(&mut self.refit, "Refit centroids");
            ui.label(small(
                "Zero removes a size limit. Packed KV needs a supported attention path.",
            ));
            if self.quality && self.gb <= 0. {
                ui.colored_label(ERROR, "Set a positive file limit for a quality search.");
            }
        });
    }

    fn snapshot(&self, run: &Run, source: &Path) -> Result<Value, String> {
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
        if !self.enabled {
            return Ok(raw);
        }
        let args = json!({
            "max_ppl_increase": self.ppl/100., "compute_budget": self.minutes*60,
            "context_length":self.context, "kv_cache":self.kv,"rotation_trials":self.rotations,
            "seed":self.seed,"method":self.method,"refit":self.refit,
            "target_device":if run.colab.enabled{"cuda"}else{self.device},
            "objective":if self.quality{"quality"}else{"smallest"},
            "max_bytes":(self.gb>0.).then(||(self.gb*1e9).round() as u64),
            "max_vram":(self.vram>0.).then(||(self.vram*1073741824.).round() as u64)
        });
        cfg.extend(args.as_object().unwrap().clone());
        Ok(raw)
    }

    pub fn prepare(&self, run: &Run, root: &Path) -> Result<Run, String> {
        if !self.enabled && run.volume_model_path()?.is_none() {
            return Ok(run.clone());
        }
        let path = root.join(run.recipe.trim());
        let raw = self.snapshot(run, &path)?;
        Self::store(run, root, &raw)
    }

    pub fn assignment(&self, run: &Run, root: &Path) -> Result<Run, String> {
        let raw = self.snapshot(run, &root.join(run.recipe.trim()))?;
        if raw["smoke"] == true || raw["plan_only"] == true || raw["regression_only"] == true {
            return Err("Select a searchable recipe in Optimise.".into());
        }
        if run.volume_model_path()?.is_some() {
            run.check_volume_model(true)?;
            return Self::store(run, root, &raw);
        }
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
            return Err("Enable local model upload in Optimise before assigning to Colab.".into());
        }
        Self::store(run, root, &raw)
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

fn expand(root: &Path, path: &str) -> std::path::PathBuf {
    if let Some(suffix) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return Path::new(&home).join(suffix);
    }
    root.join(path)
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
                .map(|n| format!("{:.4} GB", n as f64 / 1e9))
                .unwrap_or_else(|| "Unavailable".into())
        };
        for (label, key) in [
            ("Source weights", "source_bytes"),
            ("Serving floor", "minimum_serving_bytes"),
            ("Minimum disk", "estimate_min_disk_bytes"),
        ] {
            ui.horizontal(|ui| {
                ui.label(small(label));
                ui.label(bold(bytes(&p[key]), 15., c));
            });
        }
        ui.separator();
        Grid::new("projection").spacing([35., 9.]).show(ui, |ui| {
            for label in ["Precision", "Tensors", "With KV and workspace"] {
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
        if let Some(notes) = p["budget_conflicts"].as_array() {
            for note in notes {
                ui.colored_label(ERROR, note.to_string());
            }
        }
    });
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
}
