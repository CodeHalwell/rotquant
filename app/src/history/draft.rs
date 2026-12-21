//! Recover a study's inputs. Only an explicit Duplicate click writes a new recipe.
use super::{Run, present, read, regular_path};
use serde_json::{Value, json};
use std::{
    fs, io,
    io::Write,
    path::{Path, PathBuf},
    time::SystemTime,
};

#[derive(PartialEq)]
pub(super) struct Study {
    tiers: Vec<String>,
    rounds: u32,
    model: String,
    data: Option<String>,
    revision: Option<String>,
    settings: Value,
    colab: bool,
    local_only: bool,
    pub summary: String,
    pub details: Vec<(&'static str, String)>,
}

// Never resolve a remote output_dir against the local machine. Only its generated
// study name is meaningful inside the collected, fixed output/results layout.
fn folder(file: &Path, report: &Value, colab: bool) -> io::Result<PathBuf> {
    let dir = file
        .parent()
        .ok_or_else(|| io::Error::other("Missing study folder."))?;
    if !colab {
        return Ok(dir.to_owned());
    }
    let name = report["output_dir"]
        .as_str()
        .and_then(|s| s.rsplit('/').next())
        .filter(|s| {
            s.strip_prefix("study-").is_some_and(|suffix| {
                (1..=96).contains(&suffix.len())
                    && suffix
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
            })
        })
        .ok_or_else(|| io::Error::other("Collected study folder unavailable."))?;
    Ok(dir.join("results").join(name))
}

fn safe_text(value: &Value) -> Option<&str> {
    value.as_str().filter(|s| {
        (1..=4096).contains(&s.len()) && s.trim() == *s && !s.chars().any(char::is_control)
    })
}

fn local_path(value: &Value) -> Option<&str> {
    safe_text(value).filter(|s| Path::new(s).is_absolute())
}

fn hub_name(s: &str) -> bool {
    let parts = s.split('/').collect::<Vec<_>>();
    parts.len() <= 2
        && parts.iter().all(|p| {
            (1..=96).contains(&p.len())
                && !p.starts_with(['.', '-'])
                && !p.ends_with(['.', '-'])
                && p.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
}

fn settings(source: &Value) -> io::Result<Value> {
    let Some(fields) = source.as_object() else {
        return Err(io::Error::other("Missing compression settings."));
    };
    let mut clean = json!({});
    // Only optimiser controls belong in a copy. Keep execution, transfer,
    // prior-checkpoint and holdout choices separate from the recipe.
    for (k, v) in fields {
        let allowed = match k.as_str() {
            "refit" | "joint" | "history" => v.is_boolean(),
            "target_device" | "dtype" | "kv_cache" | "method" | "vocabulary" | "objective" => {
                safe_text(v).is_some_and(|s| {
                    s.len() <= 32
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                })
            }
            "bits" | "ternary_blocks" => v.as_array().is_some_and(|items| {
                items.len() <= 128
                    && items
                        .iter()
                        .all(|x| x.is_u64() || x == "ternary" || x == "binary")
            }),
            "max_ppl_increase" | "teacher_top_k" | "max_teacher_kl" | "min_top1_agreement"
            | "max_cache_kl" | "min_cache_top1" | "max_bytes" | "max_vram" | "workspace_bytes"
            | "context_length" | "compute_budget" | "seed" | "group_size"
            | "calibration_tokens" | "eval_length" | "max_trials" | "block_trials"
            | "rotation_trials" | "refine_sites" | "qat_steps" | "entropy_beta" | "rate_steps"
            | "rate_lambda" | "prefix_cache_bytes" | "vision_bits" | "vision_w3_mlps" => {
                v.is_number() || v.is_null()
            }
            _ => continue,
        };
        if !allowed {
            return Err(io::Error::other("Invalid compression settings."));
        }
        clean[k] = v.clone();
    }
    Ok(clean)
}

impl Study {
    pub fn load(file: &Path, report: &Value, colab: bool, budget: &mut u64) -> io::Result<Self> {
        let invalid = || io::Error::other("Incomplete or inconsistent study settings.");
        if report["format"] != "rotquant-study-v1" {
            return Err(invalid());
        }
        let rounds = report["rounds"]
            .as_u64()
            .filter(|n| (1..=32).contains(n))
            .ok_or_else(invalid)? as u32;
        let mut tiers = Vec::new();
        for tier in report["tiers"].as_array().ok_or_else(invalid)? {
            let t = tier.as_str().ok_or_else(invalid)?;
            if !matches!(t, "RQ1" | "RQ2" | "RQ3" | "RQ4" | "RQ5" | "RQ6" | "RQ8")
                || tiers.iter().any(|v| v == t)
            {
                return Err(invalid());
            }
            tiers.push(t.to_string());
        }
        if tiers.is_empty() {
            return Err(invalid());
        }
        let dir = folder(file, report, colab)?;
        regular_path(&dir)?;
        if colab {
            let (stored, _) = read(&dir.join("study.json"), budget)?;
            if [
                "format",
                "model",
                "tiers",
                "rounds",
                "recipe_sha256",
                "revision",
            ]
            .iter()
            .any(|k| stored[*k] != report[*k])
            {
                return Err(invalid());
            }
        }
        let effective = dir.join("effective.json");
        let resolved = present(&effective);
        let (config, _) = read(
            &if resolved {
                effective
            } else {
                dir.join("recipe.json")
            },
            budget,
        )?;
        if config["format"] != "rotquant-recipe-v1"
            || (resolved && config["model"] != report["model"])
        {
            return Err(invalid());
        }
        let model = safe_text(&report["model"]).ok_or_else(invalid)?;
        let hub = hub_name(model);
        if !hub && !Path::new(model).is_absolute() {
            return Err(invalid());
        }
        let local_only = colab && !hub;
        let revision = if hub && !report["revision"].is_null() {
            Some(
                safe_text(&report["revision"])
                    .filter(|r| r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or_else(invalid)?
                    .to_string(),
            )
        } else {
            None
        };
        let data = if resolved && !colab {
            local_path(&config["data"]).map(str::to_owned)
        } else {
            None
        };
        let settings = settings(&config["settings"])?;
        let mut parts = vec![
            tiers.join("  "),
            format!("{rounds} round{}", if rounds == 1 { "" } else { "s" }),
        ];
        if let Some(method) = settings["method"].as_str() {
            parts.push(method.to_uppercase());
        }
        if let Some(device) = settings["target_device"].as_str() {
            parts.push(device.to_uppercase());
        }
        let mut details = vec![("Source", model.to_string())];
        if let Some(r) = &revision {
            details.push(("Revision", r.clone()));
        }
        if let Some(d) = &data {
            details.push(("Development", d.clone()));
        }
        if let Some(bytes) = settings["max_bytes"].as_u64() {
            details.push(("File limit", format!("{:.3} GB", bytes as f64 / 1e9)));
        }
        if let Some(ppl) = settings["max_ppl_increase"].as_f64() {
            details.push(("PPL limit", format!("{:+.2}%", ppl * 100.)));
        }
        for (key, label) in [
            ("objective", "Objective"),
            ("context_length", "Context"),
            ("kv_cache", "KV cache"),
            ("seed", "Seed"),
            ("compute_budget", "Budget (seconds)"),
        ] {
            if !settings[key].is_null() {
                details.push((
                    label,
                    settings[key]
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| settings[key].to_string()),
                ));
            }
        }
        Ok(Self {
            tiers,
            rounds,
            model: model.into(),
            data,
            revision,
            settings,
            colab,
            local_only,
            summary: parts.join("   ·   "),
            details,
        })
    }

    pub fn notice(&self) -> &'static str {
        if self.local_only {
            "Opens a local draft. Choose the model and development file again."
        } else if self.colab {
            "Opens a local draft. Choose the development file again."
        } else {
            "Opens an editable local draft. Confirmation and uploads stay off."
        }
    }

    pub fn duplicate(&self, root: &Path, base: &Run) -> io::Result<Run> {
        let mut draft = base.clone();
        draft.colab = Default::default();
        draft.confirm = false;
        draft.holdout_data.clear();
        draft.offline = true;
        draft.rounds = self.rounds;
        draft.tiers = self.tiers.clone();
        draft.data = self.data.clone().unwrap_or_default();
        // The SDK treats --model as a local override and clears the revision.
        // Keep Hub identity pinned in the recipe and any host path in the form.
        draft.model = if self.local_only || hub_name(&self.model) {
            String::new()
        } else {
            self.model.clone()
        };
        let mut recipe = json!({
            "format":"rotquant-recipe-v1",
            "model": if self.local_only { "<choose a model>" } else { &self.model },
            "settings":self.settings,
        });
        if let Some(rev) = &self.revision {
            recipe["revision"] = json!(rev);
        }
        if self.colab {
            recipe["settings"]["target_device"] = json!("auto");
        }
        if draft.output_root.trim().is_empty() {
            draft.output_root = root.join("runs").display().to_string();
        }
        regular_path(root)?;
        let dir = root.join("runs/studio-recipes");
        for d in [root.join("runs"), dir.clone()] {
            if !present(&d) {
                fs::create_dir(&d)?;
            }
            regular_path(&d)?;
        }
        let tick = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = dir.join(format!("duplicate-{tick}.json"));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let bytes = serde_json::to_vec_pretty(&recipe)?;
        options.open(&path)?.write_all(&bytes)?;
        draft.recipe = path.display().to_string();
        Ok(draft)
    }
}
