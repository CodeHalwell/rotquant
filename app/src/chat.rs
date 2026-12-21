//! Per-release chat controls. Only typed numeric settings and toggles can reach disk.
use super::style::{ERROR, MUTED, mono, small};
use eframe::egui::{ComboBox, DragValue, Grid, TextEdit, Ui};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sampling {
    temperature: f64,
    top_p: f64,
    top_k: i32,
    min_p: f64,
    repeat_penalty: f64,
    presence_penalty: f64,
    seed: i64,
    max_tokens: u32,
}

const BALANCED: Sampling = Sampling {
    temperature: 0.7,
    top_p: 0.95,
    top_k: -1,
    min_p: 0.,
    repeat_penalty: 1.,
    presence_penalty: 0.,
    seed: -1,
    max_tokens: 0,
};

const PRESETS: [(&str, Sampling); 3] = [
    ("Balanced", BALANCED),
    (
        "Precise",
        Sampling {
            temperature: 0.2,
            top_p: 0.9,
            top_k: 40,
            ..BALANCED
        },
    ),
    (
        "Creative",
        Sampling {
            temperature: 1.0,
            top_p: 0.98,
            ..BALANCED
        },
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Controls {
    sampling: Sampling,
    enter_sends: bool,
    show_context: bool,
    #[serde(default)]
    protect_repetition: bool,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            sampling: BALANCED,
            enter_sends: true,
            show_context: true,
            protect_repetition: false,
        }
    }
}

impl Controls {
    fn checked(self) -> io::Result<Self> {
        let s = self.sampling;
        if !(0.0..=2.0).contains(&s.temperature)
            || !(0.0..=1.0).contains(&s.top_p)
            || !(-1..=248_320).contains(&s.top_k)
            || !(0.0..=1.0).contains(&s.min_p)
            || !(0.1..=2.0).contains(&s.repeat_penalty)
            || !(-2.0..=2.0).contains(&s.presence_penalty)
            || !(-1..=i64::from(u32::MAX)).contains(&s.seed)
            || s.max_tokens > 131_072
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Sampling settings outside the supported range",
            ));
        }
        Ok(self)
    }

    fn load(path: &Path, protect_by_default: bool) -> io::Result<Self> {
        let meta = path.symlink_metadata()?;
        if !meta.is_file() || meta.len() > 4096 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Expected a small settings file",
            ));
        }
        let bytes = fs::read(path)?;
        let mut controls = serde_json::from_slice::<Self>(&bytes)?.checked()?;
        // Older profiles predate the switch. Keep an explicit false even on 12 GB.
        if protect_by_default
            && serde_json::from_slice::<Value>(&bytes)?
                .get("protect_repetition")
                .is_none()
        {
            controls.protect_repetition = true;
        }
        Ok(controls)
    }

    fn save(self, path: &Path) -> io::Result<()> {
        use std::io::Write;
        let bytes = serde_json::to_vec_pretty(&self.checked()?)?;
        fs::create_dir_all(path.parent().unwrap())?;
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut f = fs::File::create_new(&tmp)?;
        let result = f
            .write_all(&bytes)
            .and_then(|_| f.sync_all())
            .and_then(|_| fs::rename(&tmp, path));
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }
}

fn settings_path(model: &str) -> Option<PathBuf> {
    if !matches!(model, "12gb" | "15gb" | crate::glimmer::ID) && !crate::library::valid_id(model) {
        return None;
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    #[cfg(target_os = "macos")]
    let folder = home.join("Library/Application Support");
    #[cfg(not(target_os = "macos"))]
    let folder = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".config"));
    Some(
        folder
            .join("RotQuant/Studio")
            .join(format!("chat-{model}.json")),
    )
}

#[derive(Default)]
pub struct Settings {
    profiles: HashMap<String, Profile>,
}

/// Standard llama.cpp models provide their own chat templates and reasoning defaults.
pub fn use_native_template(body: &mut Value) {
    if let Some(object) = body.as_object_mut() {
        for key in [
            "chat_template_kwargs",
            "reasoning_format",
            "reasoning_control",
            "reasoning_budget_tokens",
        ] {
            object.remove(key);
        }
    }
}

/// An incomplete reply stays visible locally. Do not condition the next
/// generation on either half of that failed turn.
pub fn incomplete(message: &Value) -> bool {
    message["role"] == "assistant"
        && (message["_loop"] == true
            || message["content"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty()))
}

fn prompt_messages(history: &[Value]) -> impl Iterator<Item = Value> + '_ {
    history.iter().enumerate().filter_map(|(i, message)| {
        let role = message["role"].as_str()?;
        let content = message["content"].as_str()?;
        match role {
            // An interrupted request with absolutely no model output can also
            // leave two adjacent questions. Keep only the pending question.
            "user"
                if history
                    .get(i + 1)
                    .is_some_and(|next| next["role"] == "user" || incomplete(next)) =>
            {
                None
            }
            "user" | "assistant" if !incomplete(message) => {
                // Explicit allowlist: thoughts, retry flags and future UI
                // metadata never enter the server's template or KV cache.
                Some(json!({"role":role,"content":content}))
            }
            _ => None,
        }
    })
}

impl Settings {
    pub fn profile(&mut self, model: &str) -> &mut Profile {
        self.profiles
            .entry(model.to_owned())
            .or_insert_with(|| Profile::load(model, settings_path(model)))
    }

    pub fn record(&mut self, model: &str, data: &Value) {
        let profile = self.profile(model);
        if let Some((index, context)) = profile.pending.take() {
            profile
                .usage
                .insert(index, (context, Usage::from_server(data)));
        }
    }
}

#[derive(Default)]
pub struct Transcript(HashMap<usize, (u32, Usage)>);

struct Usage {
    prompt: Option<u64>,
    output: Option<u64>,
    decode_ms: Option<f64>,
    rate: Option<f64>,
    details: Vec<(&'static str, String)>,
}

impl Usage {
    fn from_server(data: &Value) -> Self {
        let usage = &data["usage"];
        let times = &data["timings"];
        let prompt = usage["prompt_tokens"].as_u64().or_else(|| {
            times["prompt_n"]
                .as_u64()?
                .checked_add(times["cache_n"].as_u64()?)
        });
        let output = usage["completion_tokens"]
            .as_u64()
            .or_else(|| times["predicted_n"].as_u64());
        let cached = times["cache_n"]
            .as_u64()
            .or_else(|| usage["prompt_tokens_details"]["cached_tokens"].as_u64())
            .filter(|n| prompt.is_none_or(|total| *n <= total));
        let mut details = Vec::new();
        if let Some(total) = prompt {
            details.push(("Prompt", format!("{total} tokens")));
        }
        if let Some(n) = cached {
            let ratio = prompt.filter(|&t| t > 0).map_or(String::new(), |total| {
                format!(" ({:.0}%)", 100. * n as f64 / total as f64)
            });
            details.push(("Reused from KV cache", format!("{n} tokens{ratio}")));
        }
        let client = &data["client"];
        for (label, value) in [
            ("Prefill", &times["prompt_ms"]),
            ("First model output", &client["first_delta_ms"]),
            ("First visible answer", &client["first_answer_ms"]),
            ("Total elapsed", &client["elapsed_ms"]),
        ] {
            if let Some(ms) = value.as_f64().filter(|x| x.is_finite() && *x >= 0.) {
                details.push((label, format!("{ms:.0} ms")));
            }
        }
        if let Some(speed) = times["prompt_per_second"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.)
        {
            details.push(("Prefill speed", format!("{speed:.1} tokens/s")));
        }
        if let Some(reason) = data["finish"].as_str() {
            details.push(("Finish reason", reason.to_owned()));
        }
        let decode_ms = times["predicted_ms"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.);
        // The pinned server counts the first generated token during prefill.
        let rate = times["predicted_per_second"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.)
            .or_else(|| {
                Some((times["predicted_n"].as_u64()?.checked_sub(1)? as f64) * 1000. / decode_ms?)
            })
            .filter(|v| v.is_finite() && *v > 0.);
        Self {
            prompt,
            output,
            decode_ms,
            rate,
            details,
        }
    }

    fn summary(&self, context: u32, show_context: bool) -> String {
        let mut fields = vec![];
        if let Some(tokens) = self.output {
            fields.push(format!("{tokens} tokens"));
        }
        if let Some(ms) = self.decode_ms {
            fields.push(format!("{:.2} s", ms / 1000.));
        }
        if let Some(rate) = self.rate {
            fields.push(format!("{rate:.2} tokens/s"));
        }
        if show_context
            && let (Some(before), Some(generated)) = (self.prompt, self.output)
            && let Some(total) = before.checked_add(generated)
        {
            fields.push(format!("{total} / {context} context"));
        }
        fields.join("   ·   ")
    }
}

#[derive(Default)]
pub struct Profile {
    controls: Controls,
    path: Option<PathBuf>,
    saved: Option<Controls>,
    error: Option<String>,
    system: String,
    stops: String,
    usage: HashMap<usize, (u32, Usage)>,
    pending: Option<(usize, u32)>,
}

impl Profile {
    fn load(model: &str, path: Option<PathBuf>) -> Self {
        let protect_by_default = model == "12gb";
        let mut profile = Self {
            path,
            controls: Controls {
                protect_repetition: protect_by_default,
                ..Default::default()
            },
            ..Default::default()
        };
        if let Some(file) = profile.path.as_ref() {
            match Controls::load(file, protect_by_default) {
                Ok(c) => {
                    profile.controls = c;
                    profile.saved = Some(c);
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => profile.error = Some(format!("Could not load chat settings ({e})")),
            }
        }
        profile
    }

    fn save(&mut self) {
        let Some(path) = self.path.as_ref() else {
            self.error = Some("No user settings directory is available.".into());
            return;
        };
        match self.controls.save(path) {
            Ok(()) => {
                self.saved = Some(self.controls);
                self.error = None;
            }
            Err(e) => self.error = Some(format!("Could not save chat settings ({e})")),
        }
    }

    pub fn enter_sends(&self) -> bool {
        self.controls.enter_sends
    }
    pub fn swap_transcript(&mut self, other: &mut Transcript) {
        self.pending = None;
        std::mem::swap(&mut self.usage, &mut other.0);
    }
    pub fn reset_usage(&mut self) {
        self.usage.clear();
        self.pending = None;
    }
    pub fn begin_reply(&mut self, index: usize, context: u32) {
        self.usage.retain(|&i, _| i < index);
        self.pending = Some((index, context));
    }
    fn summary(&self, index: usize) -> String {
        self.usage
            .get(&index)
            .map_or_else(String::new, |(context, u)| {
                u.summary(*context, self.controls.show_context)
            })
    }
    pub fn response_details(&self, ui: &mut Ui, index: usize) {
        let Some((_, usage)) = self.usage.get(&index) else {
            return;
        };
        let summary = self.summary(index);
        let title = if summary.is_empty() {
            "Response details".to_owned()
        } else {
            summary
        };
        eframe::egui::CollapsingHeader::new(mono(title, MUTED))
            .id_salt(("timing",index))
            .show(ui, |ui| {
                Grid::new(("metrics",index)).num_columns(2).show(ui, |ui| {
                    for (label,value) in &usage.details {
                        ui.label(small(*label));
                        ui.label(mono(value,MUTED));
                        ui.end_row();
                    }
                });
                ui.label(small("Output includes thinking tokens. First visible answer measures when the answer itself began. Timings start at local request launch."));
            });
    }

    pub fn request(&self, history: &[Value], context: u32) -> Value {
        let mut messages = Vec::with_capacity(history.len() + 1);
        if !self.system.trim().is_empty() {
            messages.push(json!({"role":"system","content":self.system.trim()}));
        }
        messages.extend(prompt_messages(history));
        let options = self.controls.sampling;
        let mut body = json!({
            "messages":messages,
            "temperature":options.temperature, "top_p":options.top_p,
            "top_k":options.top_k, "min_p":options.min_p,
            "repeat_penalty":options.repeat_penalty, "presence_penalty":options.presence_penalty,
            "chat_template_kwargs":{"enable_thinking":true}, "reasoning_format":"auto",
            "reasoning_control":true, "reasoning_budget_tokens":512
        });
        if self.controls.protect_repetition {
            crate::chat_retry::protect(&mut body);
        }
        if options.max_tokens > 0 {
            body["max_tokens"] = json!(options.max_tokens.min(context));
        }
        if options.seed >= 0 {
            body["seed"] = json!(options.seed);
        }
        let stops: Vec<_> = self.stops.lines().filter(|s| !s.is_empty()).collect();
        if !stops.is_empty() {
            body["stop"] = json!(stops);
        }
        body
    }

    pub fn glimmer_controls(&mut self, ui: &mut Ui) {
        ui.label(small("Greedy decoding · Low reasoning · Final-layer draft"));
        ui.horizontal(|ui| {
            ui.label("Maximum output tokens");
            ui.add(
                DragValue::new(&mut self.controls.sampling.max_tokens)
                    .range(0..=crate::glimmer::CONTEXT),
            );
            ui.label(small("0 uses the remaining context"));
        });
        ui.label("System prompt");
        ui.add(
            TextEdit::multiline(&mut self.system)
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        ui.checkbox(&mut self.controls.enter_sends, "Enter sends");
        ui.checkbox(&mut self.controls.show_context, "Show context usage");
        if ui
            .button("Save preferences")
            .on_hover_text("The system prompt stays in memory.")
            .clicked()
        {
            self.save();
        }
        if let Some(error) = &self.error {
            ui.colored_label(ERROR, error);
        }
    }

    pub fn controls(&mut self, ui: &mut Ui, context: u32) {
        eframe::egui::CollapsingHeader::new("Generation settings")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Preset");
                    let name = if self.saved == Some(self.controls) {
                        "Saved"
                    } else {
                        PRESETS
                            .iter()
                            .find(|(_, s)| self.controls.sampling == *s)
                            .map_or("Custom", |(label, _)| label)
                    };
                    ComboBox::from_id_salt("chat-preset")
                        .selected_text(name)
                        .show_ui(ui, |ui| {
                            for (label, options) in PRESETS {
                                if ui.selectable_label(name == label, label).clicked() {
                                    self.controls.sampling = options;
                                }
                            }
                            if let Some(saved) = self.saved
                                && ui.selectable_label(name == "Saved", "Saved").clicked()
                            {
                                self.controls = saved;
                            }
                        });
                    if ui.button("Save settings").clicked() {
                        self.save();
                    }
                });
                ui.label(small(
                    "Save sampling and chat preferences for this model. All text stays in memory.",
                ));
                if let Some(error) = &self.error {
                    ui.colored_label(ERROR, error);
                }
                ui.checkbox(&mut self.controls.protect_repetition, "Repetition protection")
                    .on_hover_text("Use llama.cpp DRY to discourage repeated passages. Also affects deliberate repetition.");
                ui.collapsing("Edit system prompt", |ui| {
                    ui.add(
                        TextEdit::multiline(&mut self.system)
                            .hint_text("How should the model respond?")
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );
                });
                ui.label(mono("SAMPLING", MUTED));
                let s = &mut self.controls.sampling;
                Grid::new("chat-sampling")
                    .num_columns(4)
                    .spacing([13., 7.])
                    .show(ui, |ui| {
                        ui.label("Temperature");
                        ui.add(
                            DragValue::new(&mut s.temperature)
                                .range(0.0..=2.0)
                                .speed(0.01)
                                .max_decimals(2),
                        );
                        ui.label("Top P");
                        ui.add(
                            DragValue::new(&mut s.top_p)
                                .range(0.0..=1.0)
                                .speed(0.01)
                                .max_decimals(2),
                        );
                        ui.end_row();
                        ui.label("Top K");
                        ui.add(DragValue::new(&mut s.top_k).range(-1..=248_320))
                            .on_hover_text("Set to -1 to keep the full vocabulary.");
                        ui.label("Min P");
                        ui.add(
                            DragValue::new(&mut s.min_p)
                                .range(0.0..=1.0)
                                .speed(0.01)
                                .max_decimals(2),
                        );
                        ui.end_row();
                        ui.label("Repetition penalty");
                        ui.add(
                            DragValue::new(&mut s.repeat_penalty)
                                .range(0.1..=2.0)
                                .speed(0.01)
                                .custom_formatter(|n, _| {
                                    if n == 1.0 {
                                        "Off".into()
                                    } else {
                                        format!("{n:.2}")
                                    }
                                }),
                        );
                        ui.label("Presence penalty");
                        ui.add(
                            DragValue::new(&mut s.presence_penalty)
                                .range(-2.0..=2.0)
                                .speed(0.01)
                                .custom_formatter(|n, _| {
                                    if n == 0.0 {
                                        "Off".into()
                                    } else {
                                        format!("{n:.2}")
                                    }
                                }),
                        );
                        ui.end_row();
                        ui.label("Max tokens");
                        ui.add(
                            DragValue::new(&mut s.max_tokens)
                                .range(0..=context)
                                .speed(8.)
                                .custom_formatter(|n, _| {
                                    if n == 0.0 {
                                        "Max".into()
                                    } else {
                                        format!("{n:.0}")
                                    }
                                }),
                        )
                        .on_hover_text("Set to 0 to use the remaining context.");
                        ui.label("Seed");
                        ui.add(
                            DragValue::new(&mut s.seed)
                                .range(-1..=i64::from(u32::MAX))
                                .custom_formatter(|n, _| {
                                    if n < 0. {
                                        "Random".into()
                                    } else {
                                        format!("{n:.0}")
                                    }
                                }),
                        );
                        ui.end_row();
                    });
                ui.collapsing("Stop sequences", |ui| {
                    ui.add(
                        TextEdit::multiline(&mut self.stops)
                            .hint_text("One literal sequence per line")
                            .desired_rows(2)
                            .desired_width(f32::INFINITY),
                    );
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut self.controls.enter_sends, "Enter sends");
                    ui.checkbox(&mut self.controls.show_context, "Show context usage");
                });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_profiles_keep_opt_in_protection() {
        let mut settings = serde_json::to_value(Controls::default()).unwrap();
        settings
            .as_object_mut()
            .unwrap()
            .remove("protect_repetition");
        let mut p = Profile {
            controls: serde_json::from_value(settings).unwrap(),
            ..Default::default()
        };
        let baseline = p.request(&[], 8192);
        assert!(baseline.get("dry_multiplier").is_none());
        p.controls.protect_repetition = true;
        let mut expected = baseline.clone();
        crate::chat_retry::protect(&mut expected);
        assert_eq!(p.request(&[], 8192), expected);
        assert_eq!(Profile::default().request(&[], 8192), baseline);
        assert!(
            serde_json::from_value::<Controls>(serde_json::to_value(p.controls).unwrap())
                .unwrap()
                .protect_repetition
        );
    }

    #[test]
    fn only_the_published_twelve_gb_profile_starts_protected() {
        let base = Profile::default().request(&[], 8192);
        for name in ["15gb", "custom-12gb", "qwen4", "other"] {
            assert_eq!(Profile::load(name, None).request(&[], 8192), base);
        }
        let mut protected = base;
        crate::chat_retry::protect(&mut protected);
        assert_eq!(Profile::load("12gb", None).request(&[], 8192), protected);
    }

    #[test]
    fn chat_request_keeps_display_history_separate() {
        let history = [json!({"role":"user","content":"Hello"})];
        let mut p = Profile::default();
        let base = p.request(&history, 8192);
        assert_eq!(base["temperature"], 0.7);
        assert_eq!(base["top_p"], 0.95);
        assert_eq!(base["top_k"], -1);
        assert_eq!(base["repeat_penalty"], 1.);
        assert_eq!(base["presence_penalty"], 0.);
        assert_eq!(base["reasoning_budget_tokens"], 512);
        for key in ["max_tokens", "seed", "stop"] {
            assert!(base.get(key).is_none());
        }
        p.system = "Give short answers.".into();
        p.stops = "END\n\n###".into();
        p.controls.sampling = Sampling {
            seed: 42,
            max_tokens: 4096,
            ..PRESETS[1].1
        };
        let v = p.request(&history, 2048);
        assert_eq!(v["messages"][0]["role"], "system");
        assert_eq!(v["messages"][1], history[0]);
        assert_eq!(v["stop"], json!(["END", "###"]));
        assert_eq!(v["max_tokens"], 2048);
        assert_eq!(v["seed"], 42);
        assert_eq!(v["temperature"], 0.2);
    }

    #[test]
    fn local_notes_and_incomplete_pairs_never_enter_prompt_templates() {
        let history = [
            json!({"role":"system","content":"unexpected system prompt"}),
            json!({"role":"user","content":"Question","_retry":true}),
            json!({"role":"assistant","content":"Answer","_thinking":"local","reasoning_content":"local","metadata":1}),
            json!({"role":"user","content":"Skipped question"}),
            json!({"role":"assistant","content":"loop loop loop","_loop":true,"_thinking":"local"}),
            json!({"role":"user","content":"Interrupted question"}),
            json!({"role":"assistant","content":" \n ","_thinking":"stopped here"}),
            json!({"role":"user","content":"No response"}),
            json!({"role":"user","content":"Continue","_retry":true}),
        ];
        let p = Profile {
            system: "Configured system prompt".into(),
            ..Default::default()
        };
        let expected = json!([
            {"role":"system","content":"Configured system prompt"},
            {"role":"user","content":"Question"},
            {"role":"assistant","content":"Answer"},
            {"role":"user","content":"Continue"}
        ]);
        let mut request = p.request(&history, 8192);
        assert_eq!(request["messages"], expected);
        use_native_template(&mut request);
        assert_eq!(request["messages"], expected);
        assert_eq!(history[2]["_thinking"], "local");
        assert_eq!(history[4]["content"], "loop loop loop");
    }

    #[test]
    fn only_explicitly_saved_controls_survive_per_model() {
        let folder = std::env::temp_dir().join(format!(
            "rq-chat-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = folder.join("chat-12gb.json");
        let mut p = Profile::load("12gb", Some(path.clone()));
        assert!(p.controls.protect_repetition);
        p.system = "private prompt".into();
        p.stops = "private stop".into();
        p.controls.sampling.seed = 73;
        p.controls.protect_repetition = false;
        p.controls.enter_sends = false;
        assert!(!path.exists());
        p.save();
        assert!(p.error.is_none());
        let raw = fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("private") && !raw.contains("messages") && !raw.contains("system"));
        let restored = Profile::load("12gb", Some(path.clone()));
        assert_eq!(restored.controls, p.controls);
        assert!(restored.request(&[], 8192).get("dry_multiplier").is_none());
        assert!(restored.system.is_empty() && restored.stops.is_empty());
        let other = Profile::load("15gb", Some(folder.join("chat-15gb.json")));
        assert_eq!(other.controls, Controls::default());
        let mut data: Value = serde_json::from_str(&raw).unwrap();
        data.as_object_mut().unwrap().remove("protect_repetition");
        fs::write(&path, data.to_string()).unwrap();
        let migrated = Profile::load("12gb", Some(path.clone()));
        assert!(migrated.controls.protect_repetition);
        assert_eq!(migrated.controls.sampling.seed, 73);
        assert_eq!(migrated.saved, Some(migrated.controls));
        assert!(
            !Profile::load("15gb", Some(path.clone()))
                .controls
                .protect_repetition
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), data.to_string());
        data["sampling"]["temperature"] = json!(3.0);
        fs::write(&path, data.to_string()).unwrap();
        let rejected = Profile::load("12gb", Some(path.clone()));
        assert!(rejected.error.is_some());
        assert_eq!(rejected.controls, Profile::load("12gb", None).controls);
        assert!(settings_path("../invalid").is_none());
        fs::remove_file(&path).unwrap();
        fs::remove_dir(folder).unwrap();
    }

    #[test]
    fn decode_speed_is_from_server_and_usage_is_scoped_to_one_model() {
        let mut prefs = Settings::default();
        let record = json!({
            "usage":{"prompt_tokens":98,"completion_tokens":42},
            "timings":{"predicted_n":42,"predicted_ms":1000,"predicted_per_second":40.96}
        });
        prefs.profile("first").begin_reply(1, 8192);
        prefs.record("first", &record);
        let p = prefs.profile("first");
        let text = p.summary(1);
        assert!(
            text.contains("40.96 tokens/s")
                && text.contains("42 tokens")
                && text.contains("140 / 8192")
        );
        p.controls.show_context = false;
        assert!(!p.summary(1).contains("context"));
        assert!(prefs.profile("other").summary(1).is_empty());
        let t = Usage::from_server(&json!({"timings":{"predicted_n":9,"predicted_ms":200}}));
        assert_eq!(t.rate, Some(40.));
        assert!(
            Usage::from_server(&json!({}))
                .summary(8192, true)
                .is_empty()
        );
        prefs.profile("first").reset_usage();
        assert!(prefs.profile("first").summary(1).is_empty());
    }

    #[test]
    fn chat_timings_preserve_measured_zero_and_keep_older_turns_on_retry() {
        let mut prefs = Settings::default();
        let record = json!({
            "usage":{"prompt_tokens":40,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":30}},
            "timings":{"cache_n":0,"prompt_ms":25,"prompt_per_second":1600},
            "client":{"first_delta_ms":27.1,"first_answer_ms":111.8,"elapsed_ms":245.},
            "finish":"stop"
        });
        prefs.profile("m").begin_reply(1, 2048);
        prefs.record("m", &record);
        prefs.profile("m").begin_reply(3, 4096);
        prefs.record("m", &json!({"usage":record["usage"]}));
        let p = prefs.profile("m");
        assert!(p.summary(1).contains("50 / 2048"));
        assert!(p.summary(3).contains("50 / 4096"));
        let has = |index: usize, k: &str, v: &str| {
            p.usage[&index]
                .1
                .details
                .iter()
                .any(|(a, b)| *a == k && b == v)
        };
        assert!(has(1, "Reused from KV cache", "0 tokens (0%)"));
        assert!(has(3, "Reused from KV cache", "30 tokens (75%)"));
        assert!(has(1, "First visible answer", "112 ms"));
        assert!(has(1, "First model output", "27 ms"));
        assert!(has(1, "Finish reason", "stop"));
        p.begin_reply(3, 4096);
        assert!(p.summary(3).is_empty());
        assert!(!p.summary(1).is_empty());
        assert!(Usage::from_server(&json!({})).details.is_empty());
        assert!(
            Usage::from_server(&json!({"usage":{"prompt_tokens":2},"timings":{"cache_n":3}}))
                .details
                .iter()
                .all(|(k, _)| *k != "Reused from KV cache")
        );
    }
}
