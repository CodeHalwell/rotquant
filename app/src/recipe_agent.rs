//! Plan from bundled profiles or revision-pinned public Hub metadata.
//! A proposal is a file for review. There is no study, GPU or download path here.
mod hub;
mod source;
use crate::{recipe_review::Review, style::*};
use eframe::egui::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Metadata,
    Inspect,
    Blocked,
    Released,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Metadata => "Size estimates",
            Self::Inspect => "Index check",
            Self::Blocked => "Needs adapter",
            Self::Released => "Releases available",
        }
    }
}

#[derive(Deserialize)]
pub struct Target {
    pub title: String,
    pub stage: Stage,
    pub architecture: String,
    pub context: Option<usize>,
    layers: Option<usize>,
    status_label: Option<String>,
    scope: String,
    protect: String,
    check: String,
    guide: String,
    recipe: Value,
    #[serde(default)]
    tensor_bytes: std::collections::BTreeMap<u8, u64>,
    coverage: Option<f64>,
    cache_known: Option<bool>,
}

fn catalogue() -> &'static [Value] {
    static DATA: OnceLock<Vec<Value>> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(include_str!("../../recipes/model-plans.json"))
            .expect("bundled planning data")
    })
}

pub fn targets() -> &'static [Target] {
    static DATA: OnceLock<Vec<Target>> = OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(include_str!("../../recipes/model-plans.json"))
            .expect("bundled model profiles")
    })
}

impl Target {
    pub fn model(&self) -> &str {
        self.recipe["model"].as_str().unwrap_or_default()
    }

    pub fn matches(&self, search: &str) -> bool {
        let words = format!(
            "{} {} {} {}",
            self.title,
            self.model(),
            self.architecture,
            self.stage.label()
        )
        .to_lowercase();
        search
            .to_lowercase()
            .split_whitespace()
            .all(|w| words.contains(w))
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
struct Goal {
    index: usize,
    source: source::Choice,
    // 0 means uncapped. Prices are for uniformly quantised tensors only.
    gb: f64,
    quality_first: bool,
}

impl Goal {
    #[cfg(test)]
    fn propose(self) -> Value {
        self.apply(&targets()[self.index], &catalogue()[self.index])
    }

    fn apply(self, target: &Target, source: &Value) -> Value {
        let mut plan = source.clone();
        // A Hub response cannot supply previous measurements or an allocation.
        if let Some(object) = plan.as_object_mut() {
            object.remove("source_plan");
            object.remove("previous_development_review");
        }
        if target.stage == Stage::Blocked {
            return plan;
        }
        plan["evaluation"] = json!({
            "max_ppl_increase":0.02,"confidence":"one-sided 95% upper bound below limit",
            "report":["teacher KL","top-1 agreement","complete bytes"],
            "selection":"development only","confirmation":"fresh disjoint documents after freezing"
        });
        if source::supported(target, source) {
            self.source.apply(&mut plan);
        }
        if target.stage == Stage::Metadata {
            let cap = (self.gb > 0.).then(|| (self.gb * 1e9).round() as u64);
            let mut bits: Vec<_> = target
                .tensor_bytes
                .iter()
                .filter(|(_, bytes)| cap.is_none_or(|limit| **bytes <= limit))
                .map(|(width, _)| *width)
                .collect();
            if self.quality_first {
                bits.reverse();
            }
            bits.truncate(3);
            bits.sort();
            // Keep the full comparison when no uniform point fits. A mixed
            // search could still fit. Never substitute a fabricated point.
            let settings = &mut plan["recipe"]["settings"];
            if !bits.is_empty() {
                settings["bits"] = json!(bits);
            }
            if let Some(limit) = cap {
                settings["max_bytes"] = json!(limit);
                if self.quality_first {
                    settings["objective"] = json!("quality");
                }
            }
            plan["shortlist"] = json!(bits);
            plan["priority"] = json!(if self.quality_first {
                "higher precision"
            } else {
                "smaller tensors"
            });
        }
        plan
    }
}

#[derive(Default)]
pub struct Assistant {
    goal: Goal,
    hub: hub::Form,
    saved: Option<PathBuf>,
    error: Option<String>,
    pub review: Review,
}

fn save(root: &Path, plan: &Value) -> io::Result<PathBuf> {
    let mut dir = root.canonicalize()?;
    for folder in ["runs", "recipe-drafts"] {
        dir.push(folder);
        if let Err(e) = fs::create_dir(&dir)
            && (e.kind() != io::ErrorKind::AlreadyExists || !dir.symlink_metadata()?.is_dir())
        {
            return Err(e);
        }
    }
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    dir.push(format!("draft-{id}"));
    fs::create_dir(&dir)?;
    for (name, value) in [("plan.json", plan), ("recipe.json", &plan["recipe"])] {
        let file = fs::File::create_new(dir.join(name))?;
        serde_json::to_writer_pretty(file, value)?;
    }
    Ok(dir)
}

impl Assistant {
    pub fn select(&mut self, index: usize) {
        if !self.review.active() {
            *self = Self {
                goal: Goal {
                    index,
                    ..Default::default()
                },
                ..Default::default()
            };
        }
    }

    pub fn focus_url(&mut self) {
        self.hub.focus = true;
    }

    fn invalidate(&mut self) {
        self.review = Default::default();
        self.error = None;
        self.saved = None;
    }

    pub fn tick(&mut self, ctx: &Context) {
        self.review.tick(ctx);
        if self.hub.poll(ctx)
            && let Some(found) = &self.hub.found
        {
            // One immutable draft for the resolved revision. Later edits require Save draft.
            let plan = self.goal.apply(&found.target, &found.data);
            self.write(&plan);
        }
    }

    fn write(&mut self, plan: &Value) {
        match save(&crate::root(), plan) {
            Ok(path) => {
                self.error = None;
                self.saved = Some(path);
            }
            Err(e) => {
                self.error = Some(format!("Could not save the draft. {e}"));
            }
        }
    }

    pub fn show(&mut self, ui: &mut Ui, c: Color32) -> Option<Value> {
        if ui
            .add_enabled_ui(!self.review.active(), |ui| self.hub.show(ui))
            .inner
        {
            self.invalidate();
            self.goal.gb = 0.;
            self.goal.quality_first = false;
            self.goal.source = Default::default();
        }
        if self.hub.waiting() {
            return None;
        }
        let original = self.goal;
        let mut selected = original.index;
        ui.add_enabled_ui(!self.review.active(), |ui| {
            card(ui, |ui| {
                if self.hub.found.is_none() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(bold("Model", 16., WHITE));
                        ComboBox::from_id_salt("source-plan")
                            .width(295.)
                            .height(480.)
                            .selected_text(&targets()[selected].title)
                            .show_ui(ui, |ui| {
                                for (i, target) in targets().iter().enumerate() {
                                    ui.selectable_value(&mut selected, i, &target.title);
                                }
                            });
                        ui.label(bold(targets()[selected].stage.label(), 14., c));
                    });
                    if selected != original.index {
                        self.select(selected);
                    }
                }
                let (target, original) = if let Some(found) = &self.hub.found {
                    found.heading(ui, c, self.saved.is_some());
                    (&found.target, &found.data)
                } else {
                    (&targets()[selected], &catalogue()[selected])
                };
                let mut dimensions = vec![target.architecture.clone()];
                if let Some(n) = target.layers {
                    dimensions.push(format!("{n} layers"));
                }
                if let Some(n) = target.context {
                    dimensions.push(format!("{n} context"));
                }
                if let Some(found) = &self.hub.found {
                    found.details(ui, &mut dimensions);
                }
                ui.label(small(dimensions.join("   ·   ")));
                if source::supported(target, original) {
                    self.goal.source.show(ui);
                }
                if target.stage == Stage::Metadata {
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(&mut self.goal.quality_first, false, "Smaller file");
                        ui.selectable_value(&mut self.goal.quality_first, true, "Higher precision");
                        ui.label(small("File limit"));
                        ui.add(
                            DragValue::new(&mut self.goal.gb)
                                .speed(0.1)
                                .range(0.0..=1000.0)
                                .suffix(" GB"),
                        );
                        ui.label(small("0 for no limit"));
                    });
                }
            });
        });
        if self.goal != original {
            self.invalidate();
        }
        let (target, source) = self
            .hub
            .found
            .as_ref()
            .map(|found| (&found.target, &found.data))
            .unwrap_or((&targets()[self.goal.index], &catalogue()[self.goal.index]));
        let plan = self.goal.apply(target, source);
        let direct = plan.get("source_plan");
        let mut save_clicked = false;
        card(ui, |ui| {
            let title = if direct.is_some() {
                "Direct from BF16"
            } else {
                "Suggested plan"
            };
            ui.label(bold(title, 17., WHITE));
            ui.label(plan["scope"].as_str().unwrap_or(&target.scope));
            if let Some(estimate) = direct {
                source::summary(ui, estimate, c);
            }
            if let Some(coverage) = target.coverage {
                let bits = plan["shortlist"].as_array().unwrap();
                if bits.is_empty() {
                    let lowest = target.tensor_bytes.values().min().unwrap();
                    ui.colored_label(ERROR,format!("No uniform tier fits. The smallest estimate is {}. The draft keeps all tiers for inspection.",crate::results::size(*lowest)));
                }
                ui.horizontal_wrapped(|ui| {
                    for (&b, &bytes) in &target.tensor_bytes {
                        let color = if bits.contains(&json!(b)) { c } else { MUTED };
                        ui.label(bold(
                            format!("RQ{b}  {}", crate::results::size(bytes)),
                            14.,
                            color,
                        ));
                        ui.add_space(7.);
                    }
                });
                ui.label(small(format!("Estimated tensor size · {:.1}% of parameters targeted. The agent highlights up to three tiers. Allow extra space for file overhead and runtime memory.",coverage*100.)));
                if target.cache_known == Some(true)
                    && let Some(bytes) = plan["hub"]["cache_bytes"].as_u64()
                    && let Some(tokens) = plan["recipe"]["settings"]["context_length"].as_u64()
                {
                    ui.label(small(format!(
                        "Estimated cache · {} at {tokens} tokens",
                        crate::results::size(bytes)
                    )));
                } else if target.cache_known == Some(false) {
                    ui.label(small("KV memory is unknown for this attention layout."));
                }
            }
            for (label, text) in [
                (
                    "Protected",
                    plan["protect"].as_str().unwrap_or(&target.protect),
                ),
                ("Checks", plan["check"].as_str().unwrap_or(&target.check)),
            ] {
                ui.horizontal_wrapped(|ui| {
                    ui.label(bold(label, 14., WHITE));
                    ui.label(small(text));
                });
            }
            if target.stage != Stage::Blocked {
                ui.label(small("Quality target · under +2% perplexity on fresh text. Report teacher KL, top-1 agreement and complete file size."));
            }
            if let Some(steps) = plan["optimisation"].as_array() {
                let label = if direct.is_some() {
                    "Built-in skill · Qwen4 source"
                } else {
                    "Optimisation steps"
                };
                ui.collapsing(label, |ui| {
                    for (i, step) in steps.iter().filter_map(Value::as_str).enumerate() {
                        ui.label(small(format!("{}   {step}", i + 1)));
                    }
                });
            }
        });
        card(ui, |ui| {
            ui.label(bold(
                match target.stage {
                    Stage::Metadata => "Metadata recipe",
                    Stage::Inspect => "Index inspection recipe",
                    _ => "Design brief",
                },
                17.,
                WHITE,
            ));
            ui.label(small(match target.stage {
                Stage::Metadata=>"Planning only. Compression is disabled in this recipe.",
                Stage::Inspect=>"Supply the pinned config and index to the Inkling inspector. Base fitting is disabled.",
                Stage::Blocked=>"This draft records what needs checking first. It cannot start a study.",
                Stage::Released if direct.is_some()=>"The full plan includes the expert allocation. Saving a draft leaves weights and compute untouched.",
                Stage::Released=>"Use Quality to review the two releases. This draft references their separate evaluation recipes.",
            }));
            ui.horizontal_wrapped(|ui| {
                if self.saved.is_none() && ui.add(action("Save draft", c)).clicked() {
                    save_clicked = true;
                }
                if ui.button("Copy recipe JSON").clicked() {
                    ui.ctx()
                        .copy_text(serde_json::to_string_pretty(&plan["recipe"]).unwrap());
                }
                if ui.button("Copy plan").clicked() {
                    ui.ctx()
                        .copy_text(serde_json::to_string_pretty(&plan).unwrap());
                }
                if ui.button("Copy guide path").clicked() {
                    let guide = if direct.is_some() {
                        source::GUIDE
                    } else {
                        &target.guide
                    };
                    ui.ctx()
                        .copy_text(crate::root().join(guide).display().to_string());
                }
            });
            if let Some(dir) = &self.saved {
                ui.horizontal_wrapped(|ui| {
                    ui.label(small("Saved plan.json and recipe.json"));
                    if ui.small_button("Copy recipe path").clicked() {
                        ui.ctx()
                            .copy_text(dir.join("recipe.json").display().to_string());
                    }
                });
                ui.add(
                    Label::new(mono(dir.display().to_string(), MUTED))
                        .wrap()
                        .selectable(true),
                );
            }
            if let Some(error) = &self.error {
                ui.colored_label(ERROR, error);
            }
            ui.collapsing("Inspect recipe JSON", |ui| {
                ui.add(
                    Label::new(mono(
                        serde_json::to_string_pretty(&plan["recipe"]).unwrap(),
                        MUTED,
                    ))
                    .wrap()
                    .selectable(true),
                );
            });
        });
        if save_clicked {
            self.write(&plan);
        }
        Some(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goal(name: &str) -> Goal {
        Goal {
            index: targets().iter().position(|t| t.model() == name).unwrap(),
            ..Default::default()
        }
    }

    #[test]
    fn recipes_are_bounded_by_actual_coverage() {
        assert_eq!(targets().len(), 11);
        assert_eq!(targets().iter().filter(|t| t.matches("gemma 4")).count(), 5);
        let mut counts = [0; 4];
        let mut keys = std::collections::HashSet::new();
        for t in targets() {
            assert!(keys.insert(t.model()));
            let draft = goal(t.model()).propose();
            assert_eq!(draft["recipe"]["revision"].as_str().unwrap().len(), 40);
            assert_eq!(draft["config_sha256"].as_str().unwrap().len(), 64);
            match t.stage {
                Stage::Metadata => {
                    counts[0] += 1;
                    assert_eq!(draft["recipe"]["plan_only"], true);
                    assert_eq!(draft["recipe"]["settings"]["vocabulary"], "keep");
                    assert_eq!(draft["shortlist"], json!([3, 4, 5]));
                    assert_eq!(draft["recipe"]["settings"]["bits"], draft["shortlist"]);
                }
                Stage::Inspect => {
                    counts[1] += 1;
                    assert_eq!(
                        draft["recipe"],
                        serde_json::from_str::<Value>(include_str!(
                            "../../recipes/inkling-2-mini-base.json"
                        ))
                        .unwrap()
                    );
                }
                stage => {
                    counts[if stage == Stage::Blocked { 2 } else { 3 }] += 1;
                    assert_eq!(draft["recipe"]["format"], "rotquant-design-v1");
                    assert!(draft.get("shortlist").is_none());
                    assert!(draft["recipe"].get("settings").is_none());
                }
            }
        }
        assert_eq!(counts, [6, 1, 3, 1]);
    }

    #[test]
    fn priors_respect_byte_limits_and_no_fit_keeps_inspection() {
        let mut g = goal("google/gemma-4-12B");
        g.quality_first = true;
        assert_eq!(g.propose()["shortlist"], json!([5, 6, 8]));
        g.gb = 8.;
        let plan = g.propose();
        assert_eq!(plan["shortlist"], json!([3, 4]));
        assert_eq!(plan["recipe"]["settings"]["objective"], "quality");
        assert_eq!(plan["recipe"]["settings"]["max_bytes"], 8_000_000_000u64);
        g.gb = 1.;
        assert_eq!(g.propose()["shortlist"], json!([]));
        assert_eq!(
            g.propose()["recipe"]["settings"]["bits"],
            json!([3, 4, 5, 6, 8])
        );
        assert_eq!(
            goal("google/gemma-4-12B").propose()["shortlist"],
            json!([3, 4, 5])
        );
    }

    #[test]
    fn a_draft_is_private_to_its_folder_and_never_creates_a_study_request() {
        let root = std::env::temp_dir().join(format!(
            "rq-plans-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let spec = goal("Qwen/Qwen3.8-27B").propose();
        let dir = save(&root, &spec).unwrap();
        assert_ne!(dir, save(&root, &spec).unwrap());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        let read = |name: &str| {
            serde_json::from_slice::<Value>(&fs::read(dir.join(name)).unwrap()).unwrap()
        };
        assert_eq!(read("plan.json"), spec);
        assert_eq!(read("recipe.json"), spec["recipe"]);
        assert!(!root.join("runs/assignments").exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn each_stage_fits_narrow_windows() {
        let context = Context::default();
        crate::style::configure(&context);
        let mut assistant = Assistant::default();
        for i in 0..targets().len() {
            assistant.select(i);
            let _ = context.run(Default::default(), |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    ui.scope(|ui| {
                        ui.set_max_width(550.);
                        let plan = assistant.show(ui, WHITE).unwrap();
                        assert_eq!(plan["recipe"]["model"], targets()[i].model());
                        assert!(ui.min_rect().width() <= 551., "{:?}", ui.min_rect());
                    });
                });
            });
        }
    }
}
