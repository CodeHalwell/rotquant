//! A reversible first run. Generating the example never starts an experiment.
use super::*;
use std::path::Path;

struct Draft {
    run: Run,
    planner: planning::Planner,
    storage: storage::Storage,
    report: Option<Value>,
    running_plan: bool,
}

#[derive(Default)]
pub struct Example {
    pub preparing: bool,
    pub result: Option<Value>,
    previous: Option<Draft>,
}

impl Example {
    pub fn active(&self) -> bool {
        self.previous.is_some()
    }
}

pub fn synthetic_report(report: &Value) -> bool {
    report["model"].as_str().is_some_and(|value| {
        let path = Path::new(value);
        path.ends_with("synthetic-llama")
            && path
                .ancestors()
                .nth(2)
                .is_some_and(|dir| dir.ends_with("studio-examples"))
    })
}

fn sample(value: &Value, root: &Path) -> Result<Run, String> {
    let invalid = "Could not verify the example files. See Activity and try again.";
    let recipe = Path::new(value["recipe"].as_str().ok_or(invalid)?);
    let folder = recipe.parent().ok_or(invalid)?;
    if value["format"] != "rotquant-studio-example-v1"
        || folder.parent() != Some(&root.join("runs/studio-examples"))
        || !folder
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("example-"))
        || folder.is_symlink()
    {
        return Err(invalid.into());
    }
    for (key, filename) in [
        ("recipe", "recipe.json"),
        ("model", "synthetic-llama"),
        ("data", "development.jsonl"),
    ] {
        let path = folder.join(filename);
        if path.is_symlink() || path.to_str() != value[key].as_str() {
            return Err(invalid.into());
        }
    }
    let run = Run {
        recipe: value["recipe"].as_str().ok_or(invalid)?.into(),
        model: value["model"].as_str().ok_or(invalid)?.into(),
        data: value["data"].as_str().ok_or(invalid)?.into(),
        tiers: vec!["RQ3".into(), "RQ4".into()],
        rounds: 1,
        offline: true,
        ..Default::default()
    };
    let meta = planning::Planner::default().readiness(&run, root)?;
    if meta["settings"]["target_device"] != "cpu" || meta["offline"] != true {
        return Err(invalid.into());
    }
    Ok(run)
}

impl Studio {
    pub fn finish_example(&mut self, ok: bool, message: String) {
        self.example.preparing = false;
        let result = self.example.result.take().unwrap_or_default();
        if !ok {
            if message != "Stopped" {
                self.error = Some(format!("Example setup failed. {message}"));
            }
            self.log(message);
            return;
        }
        match sample(&result, &root()) {
            Ok(run) => {
                self.example.previous = Some(Draft {
                    run: std::mem::replace(&mut self.run, run),
                    planner: std::mem::take(&mut self.planner),
                    storage: std::mem::take(&mut self.storage),
                    report: self.report.take(),
                    running_plan: std::mem::take(&mut self.running_plan),
                });
                self.error = None;
                self.log("Example ready. No study has started.".into());
            }
            Err(e) => self.error = Some(e),
        }
    }

    pub fn example_bar(&mut self, ui: &mut Ui, busy: bool) {
        ui.horizontal_wrapped(|ui| {
            if self.example.preparing {
                ui.spinner();
                ui.label("Preparing a tiny model and four example documents on this computer…");
                if ui.button("Cancel").clicked() {
                    self.engine.stop(Kind::Job);
                }
            } else if self.example.active() {
                if ui.add_enabled(!busy, Button::new("Back to my setup")).clicked()
                    && let Some(draft) = self.example.previous.take()
                {
                    self.run=draft.run;
                    self.planner=draft.planner;
                    self.storage=draft.storage;
                    self.report=draft.report;
                    self.running_plan=draft.running_plan;
                    self.error=None;
                }
                ui.label(small("Sample only. Try Inspect model, then Start study or review it in Agents."));
            } else {
                if ui.add_enabled(!busy, Button::new("Try a sample")).clicked() {
                    match self.engine.prepare_example() {
                        Ok(()) => {
                            self.example.preparing=true;
                            self.error=None;
                            self.log("Creating a tiny Llama and example text locally.".into());
                        }
                        Err(e)=>self.error=Some(e),
                    }
                }
                ui.label(small("New here? Fill the form with a tiny offline CPU example. Nothing runs until you start it."));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sample_cannot_carry_a_cloud_or_confirmation_draft() {
        let dir = std::env::temp_dir().join(format!("studio-sample-{}", std::process::id()));
        let base = dir.join("runs/studio-examples/example-one");
        let model = base.join("synthetic-llama");
        std::fs::create_dir_all(&model).unwrap();
        for f in ["config.json", "tokenizer.json", "model.safetensors"] {
            std::fs::write(model.join(f), "{}").unwrap();
        }
        std::fs::write(base.join("development.jsonl"), r#"{"text":"example"}"#).unwrap();
        std::fs::write(base.join("recipe.json"),r#"{"format":"rotquant-recipe-v1","model":"./synthetic-llama","offline":true,"settings":{"target_device":"cpu"}}"#).unwrap();
        let mut value = json!({"format":"rotquant-studio-example-v1","model":model,
                             "data":base.join("development.jsonl"),"recipe":base.join("recipe.json")});
        assert!(synthetic_report(&value));
        let run = sample(&value, &dir).unwrap();
        assert_eq!(run.tiers, ["RQ3", "RQ4"]);
        assert!(run.offline && !run.colab.enabled && !run.confirm && run.rounds == 1);
        value["data"] = json!(dir.join("unrelated.jsonl"));
        assert!(sample(&value, &dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
