//! State for a single request. An edit invalidates both the answer and any saved path.
use super::*;
use crate::hub_lookup::Lookup;

pub(super) struct Found {
    pub target: Target,
    pub data: Value,
}

fn hex(v: &Value, length: usize) -> bool {
    v.as_str()
        .is_some_and(|s| s.len() == length && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl Found {
    pub fn heading(&self, ui: &mut Ui, color: Color32, saved: bool) {
        let target = &self.target;
        let label = target
            .status_label
            .as_deref()
            .unwrap_or(target.stage.label());
        ui.horizontal_wrapped(|ui| {
            ui.add(
                Label::new(bold(target.model(), 16., WHITE))
                    .wrap()
                    .selectable(true),
            );
            ui.label(bold(label, 14., color));
            if saved {
                ui.label(small("Draft saved"));
            }
        });
        let sha = target.recipe["revision"].as_str().unwrap();
        let class = self.data["hub"]["model_class"]
            .as_str()
            .unwrap_or("Class unknown");
        ui.label(small(format!("{class}   ·   Revision {}", &sha[..12])))
            .on_hover_text(sha);
    }

    pub fn details(&self, ui: &mut Ui, dimensions: &mut Vec<String>) {
        let facts = &self.data["hub"];
        if let Some(n) = facts["experts"].as_u64() {
            dimensions.push(format!("{n} experts"));
        }
        if let Some(n) = facts["parameters"].as_u64() {
            dimensions.push(if n >= 1_000_000_000 {
                format!("{:.2}B parameters", n as f64 / 1e9)
            } else {
                format!("{:.1}M parameters", n as f64 / 1e6)
            });
            if let Some(estimated) = facts["modelled_parameters"].as_u64()
                && n != estimated
            {
                ui.label(small(format!("Estimates use {estimated} modelled parameters. Verify the difference from the Hub count before compression.")));
            }
        }
        if facts["gated"] == true {
            dimensions.push("Gated".into());
        }
        if let Some(info) = self.data["source_warning"].as_str() {
            ui.label(small(info));
        }
    }

    pub fn parse(data: Value) -> Result<Self, String> {
        let invalid = "Incomplete model plan. Check the model URL and update the local planner.";
        let target: Target = serde_json::from_value(data.clone()).map_err(|_| invalid)?;
        let recipe = &target.recipe;
        let id = recipe["model"].as_str().ok_or(invalid)?;
        if id.is_empty()
            || id.len() > 193
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b))
            || !hex(&recipe["revision"], 40)
            || !data["hub"].is_object()
            || !target.guide.starts_with("docs/")
            || target.guide.contains("..")
        {
            return Err(invalid.into());
        }
        let typed = match target.stage {
            Stage::Metadata => {
                let Some(widths) = recipe["settings"]["bits"].as_array() else {
                    return Err(invalid.into());
                };
                recipe["format"] == "rotquant-recipe-v1"
                    && recipe["plan_only"] == true
                    && hex(&data["config_sha256"], 64)
                    && target.coverage.is_some_and(|f| f > 0. && f <= 1.)
                    && !widths.is_empty()
                    && widths.len() == target.tensor_bytes.len()
                    && target.tensor_bytes.iter().all(|(b, n)| {
                        matches!(b, 3 | 4 | 5 | 6 | 8) && *n > 0 && widths.contains(&json!(b))
                    })
            }
            Stage::Blocked | Stage::Released => {
                recipe["format"] == "rotquant-design-v1" && recipe["plan_only"] == true
            }
            Stage::Inspect => catalogue().iter().any(|entry| {
                entry["stage"] == "inspect"
                    && entry["recipe"] == *recipe
                    && entry["config_sha256"] == data["config_sha256"]
            }),
        };
        if !typed || (target.stage != Stage::Metadata && target.coverage.is_some()) {
            return Err(invalid.into());
        }
        Ok(Self { target, data })
    }
}

#[derive(Default)]
pub(super) struct Form {
    pub focus: bool,
    source: String,
    request: Lookup,
    pub found: Option<Found>,
    error: Option<String>,
}

impl Form {
    pub fn waiting(&self) -> bool {
        !self.source.trim().is_empty() && self.found.is_none()
    }

    pub fn begin(&mut self, root: &Path) {
        self.cancel();
        // Only the model path and revision are relevant. Never retain query strings.
        self.source = self
            .source
            .trim()
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .to_owned();
        self.error = self.request.start(root, &self.source).err();
    }

    fn cancel(&mut self) {
        self.request.cancel();
        self.found = None;
        self.error = None;
    }

    pub fn poll(&mut self, ctx: &Context) -> bool {
        let Some(result) = self.request.poll(ctx) else {
            return false;
        };
        match result.and_then(Found::parse) {
            Ok(found) => {
                self.found = Some(found);
                true
            }
            Err(err) => {
                self.error = Some(err);
                false
            }
        }
    }

    /// Returns true if an old result must be invalidated this frame.
    pub fn show(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;
        let active = self.request.active();
        let mut submit = false;
        ui.horizontal(|ui| {
            let show_catalogue = !self.source.is_empty();
            let reserve = if show_catalogue { 220. } else { 120. };
            let field = ui.add(
                TextEdit::singleline(&mut self.source)
                    .id_salt("hub-source")
                    .char_limit(4097)
                    .hint_text("Paste a Hugging Face model URL or owner/model")
                    .desired_width((ui.available_width() - reserve).max(135.)),
            );
            if std::mem::take(&mut self.focus) {
                field.request_focus();
            }
            if field.changed() {
                changed = true;
                self.cancel();
                // A complete paste is intentional. Do not submit prefixes while typing.
                submit = ui.input(|i| i.events.iter().any(|e| matches!(e, Event::Paste(_))));
            }
            submit |= field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            if active && !changed {
                if ui.button("Cancel").clicked() {
                    self.cancel();
                    self.error = Some("Lookup cancelled. Edit the URL or retry.".into());
                }
            } else {
                submit |= ui
                    .add_enabled(
                        !self.source.trim().is_empty(),
                        Button::new(if self.found.is_some() {
                            "Refresh"
                        } else {
                            "Plan model"
                        }),
                    )
                    .clicked();
            }
            if show_catalogue
                && ui
                    .button("Catalogue")
                    .on_hover_text("Clear the URL and use offline profiles")
                    .clicked()
            {
                *self = Self::default();
                changed = true;
                submit = false;
            }
        });
        if submit && !self.source.trim().is_empty() {
            self.begin(&crate::root());
            changed = true;
            ui.ctx().request_repaint();
        }
        if self.request.active() {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(small(
                    "Reading public metadata and estimating storage. No weights are requested.",
                ));
            });
        } else if let Some(message) = &self.error {
            ui.colored_label(ERROR, message);
        } else if self.found.is_none() {
            ui.label(small(
                "Pasting looks up public metadata only. Or choose a model below to plan offline.",
            ));
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(index: usize) -> Value {
        let mut row = catalogue()[index].clone();
        row["hub"] = json!({"catalogue_match":true});
        row
    }

    #[test]
    fn validate_plans_before_saving_or_reviewing() {
        for i in 0..catalogue().len() {
            assert!(Found::parse(fixture(i)).is_ok());
        }
        let mut row = fixture(1);
        row["recipe"]["model"] = json!("new/Untested");
        row["layers"] = Value::Null;
        row["context"] = Value::Null;
        let found = Found::parse(row.clone()).unwrap();
        let applied = Goal::default().apply(&found.target, &found.data);
        assert_eq!(applied["recipe"]["model"], "new/Untested");
        assert_eq!(applied["shortlist"], json!([3, 4, 5]));
        row["recipe"]["revision"] = json!("main");
        assert!(Found::parse(row).is_err());
        let mut row = fixture(1);
        row["recipe"]["plan_only"] = json!(false);
        assert!(Found::parse(row).is_err());
        let mut row = fixture(1);
        row["coverage"] = Value::Null;
        assert!(Found::parse(row).is_err());
    }

    #[test]
    fn editing_a_url_drops_the_previous_draft_immediately() {
        let ctx = Context::default();
        crate::style::configure(&ctx);
        let mut assistant = Assistant {
            hub: Form {
                source: "other/old".into(),
                found: Some(Found::parse(fixture(1)).unwrap()),
                focus: true,
                ..Default::default()
            },
            saved: Some(PathBuf::from("/prior")),
            ..Default::default()
        };
        let mut frame = |events| {
            let mut result = None;
            let _ = ctx.run(
                RawInput {
                    events,
                    ..Default::default()
                },
                |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        ui.scope(|ui| {
                            ui.set_max_width(550.);
                            result = assistant.show(ui, Color32::WHITE);
                            assert!(ui.min_rect().width() <= 551., "{:?}", ui.min_rect());
                        });
                    });
                },
            );
            result
        };
        assert!(frame(vec![]).is_some());
        assert!(frame(vec![Event::Text("x".into())]).is_none());
        assert!(assistant.hub.found.is_none());
        assert!(assistant.saved.is_none());
        assert!(assistant.hub.waiting());
        assert!(!assistant.hub.request.active());
    }
}
