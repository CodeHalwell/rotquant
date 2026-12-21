//! Offline skill for one audited source revision. The only actions are the
//! surrounding recipe planner's save, copy and optional tool-free review.
use super::{Stage, Target};
use crate::{results::size, style::*};
use eframe::egui::{Color32, Ui};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::OnceLock;

const CONFIG: &str = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba";
const SKILL: &str = include_str!("../../skills/qwen4-source/SKILL.md");
pub(super) const GUIDE: &str = "docs/qwen4_source_sdk.md";

const PREVIOUS_MANIFEST: &str = "1b0494075aef2d959d3e6b0ae648b386870fde5caa684c9768b0a71bb115b931";

// Only the SDK's public development summary may enter the draft and ACP.
// Reject extra fields at every level, including any attached final scores.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PreviousReview {
    format: String,
    manifest_sha256: String,
    artifact_bytes: u64,
    development: Measurements,
    coverage: Coverage,
    next_experiments: Vec<String>,
    quality_passed: (),
    promoted: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Measurements {
    metric: String,
    fixed_nmse: f64,
    selected_nmse: f64,
    reduction_percent: Option<f64>,
    highest_error_layers: [u8; 5],
    fallbacks: u32,
    trained_projections: u32,
    nonzero_rotations: u32,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Coverage {
    experts: u32,
    no_train_routes: u32,
    no_dev_routes: u32,
}

// Display only. Neither the holdout result nor its scores enter the ACP draft.
const PREVIOUS_RESULT: &str =
    "The 10.988 GB trial missed the quality target. Perplexity rose 71.75% on 512 fresh documents.";

impl PreviousReview {
    fn parse(raw: &str) -> Option<Self> {
        let review: Self = serde_json::from_str(raw).ok()?;
        let d = &review.development;
        let coverage = &review.coverage;
        (review.format == "rotquant-qwen4-development-review-v1"
            && !review.promoted
            && review.manifest_sha256 == PREVIOUS_MANIFEST
            && (1..=11_000_000_000).contains(&review.artifact_bytes)
            && coverage.experts == 10_240
            && coverage.no_train_routes <= coverage.experts
            && coverage.no_dev_routes <= coverage.experts
            && d.fallbacks <= coverage.experts
            && d.trained_projections <= 2 * coverage.experts
            && d.nonzero_rotations <= 2 * coverage.experts
            && d.highest_error_layers.iter().all(|&layer| layer < 40)
            && d.fixed_nmse >= 0.
            && d.selected_nmse >= 0.
            && !review.next_experiments.is_empty())
        .then_some(review)
    }

    fn show(&self, ui: &mut Ui) {
        let d = &self.development;
        let coverage = &self.coverage;
        ui.colored_label(ERROR, PREVIOUS_RESULT);
        ui.collapsing(
            format!("Previous training run · {} measured", size(self.artifact_bytes)),
            |ui| {
                let gain = d.reduction_percent.map_or(String::new(), |pct| format!(" · {pct:.1}% reduction"));
                ui.label(small(format!(
                    "Expert output NMSE · {:.4} fixed · {:.4} selected{gain}",
                    d.fixed_nmse, d.selected_nmse
                )));
                ui.label(small("Lower error means closer outputs on development examples, including tokens routed to other experts. The separate full-model result is excluded from agent review."));
                ui.label(small(format!(
                    "Of {} experts, {} had no training routes and {} had no development routes. {} pairs fell back to fixed weights.",
                    coverage.experts, coverage.no_train_routes, coverage.no_dev_routes, d.fallbacks
                )));
                ui.label(small(format!(
                    "{} trained projections · {} nonzero rotations · Highest error in layers {}",
                    d.trained_projections, d.nonzero_rotations,
                    d.highest_error_layers.map(|i| i.to_string()).join(", ")
                )));
                ui.label(bold("Suggested experiments", 14., WHITE));
                ui.label(small("Request review shares these development measurements and suggestions with your selected agent."));
                for (i, suggestion) in self.next_experiments.iter().enumerate() {
                    ui.label(small(format!("{}   {suggestion}", i + 1)));
                }
                ui.label(small(format!("Manifest · {}", &self.manifest_sha256[..12])))
                    .on_hover_text(&self.manifest_sha256);
            },
        );
    }
}

fn previous() -> Option<&'static PreviousReview> {
    static REVIEW: OnceLock<Option<PreviousReview>> = OnceLock::new();
    REVIEW
        .get_or_init(|| {
            PreviousReview::parse(include_str!("../../skills/qwen4-source/development.json"))
        })
        .as_ref()
}

fn estimates() -> &'static [Value; 3] {
    // Generated with scripts.qwen4_source_budget from pinned headers, --mode sign.
    static PLANS: OnceLock<[Value; 3]> = OnceLock::new();
    PLANS.get_or_init(|| {
        serde_json::from_str(include_str!("../../skills/qwen4-source/plans.json"))
            .expect("bundled Qwen4 plans")
    })
}

pub(super) fn supported(target: &Target, original: &Value) -> bool {
    let pin = &estimates()[0];
    target.stage == Stage::Released
        && target.architecture == "qwen4_moe"
        && target.layers == Some(40)
        && target.recipe["model"] == pin["model"]
        && target.recipe["revision"] == pin["revision"]
        && original["config_sha256"] == CONFIG
}

#[derive(Default, Clone, Copy, PartialEq)]
pub(super) struct Choice(usize);

impl Choice {
    pub(super) fn show(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(small("Plan from BF16"));
            for (i, label) in ["11 GB", "10.5 GB", "10 GB", "Compare releases"]
                .iter()
                .enumerate()
            {
                ui.selectable_value(&mut self.0, i, *label);
            }
        });
    }

    pub(super) fn apply(self, draft: &mut Value) {
        let Some(estimate) = estimates().get(self.0) else {
            return;
        };
        let cap = estimate["budget_bytes"].as_u64().unwrap() as f64 / 1e9;
        let scope = format!(
            "Target {cap} GB from the original BF16 text model or its verified DFloat11 cache. Compare fixed and learned rotations with teacher-guided quantisation-aware training. Use 5-bit dense projections and 17-byte n-gram rows."
        );
        let protect = "Keep routers, shared experts, attention indexers and recurrent controls in source precision.";
        let check = "Reload and check for coding loops before using fresh documents.";
        draft["source_plan"] = estimate.clone();
        if let Some(review) = previous() {
            draft["previous_development_review"] = json!(review);
        }
        draft["built_in_skill"] = json!("qwen4-source");
        draft["status_label"] = json!("Source estimate");
        draft["guide"] = json!(GUIDE);
        draft["scope"] = json!(scope);
        draft["protect"] = json!(protect);
        draft["check"] = json!(check);
        draft["optimisation"] = json!(
            SKILL
                .split_once("\n---\n")
                .expect("bundled skill front matter")
                .1
                .trim()
                .split("\n\n")
                .collect::<Vec<_>>()
        );
        draft["recipe"]["scope"] = json!(scope);
        draft["recipe"]["protect"] = json!(protect);
        draft["recipe"]["validate"] = json!(check);
        draft["recipe"]["expert_bits"] = json!([1, 2]);
        draft["evaluation"]["report"] = json!([
            "complete bytes",
            "teacher KL",
            "top-1 agreement",
            "top-8 routing overlap",
            "unprotected repeat cycles",
            "new capped copies"
        ]);
    }
}

pub(super) fn summary(ui: &mut Ui, estimate: &Value, c: Color32) {
    ui.horizontal_wrapped(|ui| {
        let projected = size(estimate["projected_bytes"].as_u64().unwrap());
        ui.label(bold(format!("Estimated package   {projected}"), 15., c));
        ui.label(small("This draft has not been measured"));
    });
    ui.label(small(
        "Audited source · 111.036 GB of text weights across 40 layers. Quality shows measured results for the separate 12 GB and 15 GB releases.",
    ));
    ui.collapsing("Estimated allocation", |ui| {
        let fixed = &estimate["fixed_bytes"];
        let roles = &estimate["roles"];
        let percent = |role: &str| 100. * roles[role]["ternary_fraction"].as_f64().unwrap();
        ui.label(small(format!(
            "10,240 routed experts · {:.3} bits per weight including scales and rotations",
            estimate["routed_bpw"].as_f64().unwrap()
        )));
        ui.label(small(format!(
            "Ternary rows · {:.1}% gate and up · {:.1}% down. Remaining rows use binary weights.",
            percent("gate_up"),
            percent("down")
        )));
        for (name, value) in [
            ("Routed experts", &estimate["routed_bytes"]),
            ("N-gram table", &fixed["ple"]),
            ("Dense body and vocabulary", &fixed["body"]),
            ("Shared experts", &fixed["shared_bf16"]),
            ("Routers", &fixed["routers_bf16"]),
            ("Tokenizer", &fixed["tokenizer"]),
            ("File overhead reserve", &fixed["framing_reserve"]),
        ] {
            ui.label(small(format!("{name}   {}", size(value.as_u64().unwrap()))));
        }
    });
    if let Some(review) = previous() {
        review.show(ui);
    } else {
        ui.label(small("Previous development review unavailable."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe_agent::{Goal, catalogue, targets};

    #[test]
    fn displayed_result_matches_the_checked_model_and_stays_out_of_agent_input() {
        let evidence: Value = serde_json::from_str(include_str!(
            "../../../research/results/qwen4_source_2026_12_15.json"
        ))
        .unwrap();
        let result = &evidence["confirmation"];
        assert_eq!(result["model"]["manifest_sha256"], PREVIOUS_MANIFEST);
        assert_eq!(result["confirmed_below_2_percent"], false);
        let quality = &result["measurements"]["quality"];
        assert_eq!(quality["documents"], 512);
        let change = format!("{:.2}%", quality["ppl_change_percent"].as_f64().unwrap());
        assert!(PREVIOUS_RESULT.contains(&change));
        assert!(
            !serde_json::to_string(previous().unwrap())
                .unwrap()
                .contains(&change)
        );
    }

    fn source_goal() -> Goal {
        let index = targets()
            .iter()
            .position(|t| t.model() == "Qwen/Qwen4-35B-A3B")
            .unwrap();
        Goal {
            index,
            ..Default::default()
        }
    }

    #[test]
    fn source_budgets_stay_unmeasured_and_plan_only() {
        for (index, cap) in [11_000_000_000u64, 10_500_000_000, 10_000_000_000]
            .into_iter()
            .enumerate()
        {
            let draft = Goal {
                source: Choice(index),
                ..source_goal()
            }
            .propose();
            let est = &draft["source_plan"];
            assert_eq!(est["budget_bytes"], cap);
            assert_eq!(draft["recipe"]["plan_only"], true);
            assert_eq!(draft["recipe"]["revision"], est["revision"]);
            assert_eq!(est["status"], "estimate");
            assert!(est["artifact_bytes"].is_null() && est["quality_passed"].is_null());
            let previous_run = &draft["previous_development_review"];
            assert!(!draft.to_string().contains("71.75"));
            assert_eq!(
                previous_run,
                &serde_json::from_str::<Value>(include_str!(
                    "../../skills/qwen4-source/development.json"
                ))
                .unwrap()
            );
            assert!(
                previous_run["artifact_bytes"]
                    .as_u64()
                    .is_some_and(|n| n > 0)
            );
            assert!(previous_run["quality_passed"].is_null());
            assert_eq!(previous_run["promoted"], false);
            assert!(
                !previous_run["next_experiments"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            assert!(est.get("previous_development_review").is_none());
            assert!(draft["recipe"].get("previous_development_review").is_none());
            assert_eq!(est["source"]["tensors"], 1102);
            let fixed = est["fixed_bytes"]
                .as_object()
                .unwrap()
                .values()
                .map(|v| v.as_u64().unwrap())
                .sum::<u64>();
            let total = fixed + est["routed_bytes"].as_u64().unwrap();
            assert_eq!(est["projected_bytes"], total);
            assert!(total <= cap);
            assert_eq!(draft["evaluation"]["selection"], "development only");
            assert_eq!(
                draft["evaluation"]["confirmation"],
                "fresh disjoint documents after freezing"
            );
            let guidance = draft["optimisation"].to_string();
            for term in [
                "expert NMSE",
                "Reload",
                "sdk.review_qwen4_source(run, manifest_sha256=pin)",
                "sdk.review_qwen4_interventions",
                "sdk.capture_qwen4_df11",
                "sdk.plan_qwen4_matched",
                "sdk.run_qwen4_matched",
                "sdk.review_qwen4_matched",
                "Only windows 0–47",
                "sdk.qwen4_name",
                "cannot load directly into llama.cpp",
                "fresh holdouts",
                "qwen4_source_holdout",
                "--exclude-lock",
                "original shared ledger",
                "out of optimisation and agent feedback",
                "repetition protection off",
            ] {
                assert!(guidance.contains(term));
            }
            assert!(draft.get("command").is_none());
        }
    }

    #[test]
    fn previous_run_guidance_expands_without_overflow_or_actions() {
        use eframe::egui::{CentralPanel, Context};
        let ctx = Context::default();
        crate::style::configure(&ctx);
        ctx.style_mut(|style| style.animation_time = 0.);
        let height = |expanded| {
            ctx.memory_mut(|m| m.set_everything_is_visible(expanded));
            let mut height = 0.;
            let output = ctx.run(Default::default(), |ctx| {
                CentralPanel::default().show(ctx, |ui| {
                    ui.scope(|ui| {
                        ui.set_max_width(480.);
                        previous().unwrap().show(ui);
                        assert!(ui.min_rect().width() <= 481.);
                        height = ui.min_rect().height();
                    });
                });
            });
            assert!(output.platform_output.commands.is_empty());
            height
        };
        assert!(height(false) + 100. < height(true));
    }

    #[test]
    fn development_review_fails_closed_on_added_scores_or_changed_contract() {
        let original = json!(previous().unwrap());
        for key in ["", "/development", "/coverage"] {
            let mut review = original.clone();
            review.pointer_mut(key).unwrap()["confirmation"] = json!({"ppl_change_percent": 0.1});
            assert!(PreviousReview::parse(&review.to_string()).is_none());
        }
        for (key, value) in [
            ("/promoted", json!(true)),
            ("/quality_passed", json!(false)),
            ("/manifest_sha256", json!("a".repeat(64))),
            ("/coverage/experts", json!(256)),
            ("/next_experiments", json!([])),
        ] {
            let mut review = original.clone();
            *review.pointer_mut(key).unwrap() = value;
            assert!(
                PreviousReview::parse(&review.to_string()).is_none(),
                "{key}"
            );
        }
    }

    #[test]
    fn release_comparison_and_unverified_revisions_never_get_source_estimates() {
        let goal = source_goal();
        let compare = Goal {
            source: Choice(3),
            ..goal
        }
        .propose();
        assert!(compare.get("source_plan").is_none());
        assert!(compare.get("previous_development_review").is_none());
        assert_eq!(compare["recipe"], catalogue()[goal.index]["recipe"]);
        for key in ["revision", "config_sha256", "model"] {
            let mut original = catalogue()[goal.index].clone();
            original["previous_development_review"] = json!({"confirmation": "forged"});
            if key == "config_sha256" {
                original[key] = json!("0".repeat(64));
            } else {
                original["recipe"][key] = json!("0".repeat(40));
            }
            let target = serde_json::from_value(original.clone()).unwrap();
            let draft = goal.apply(&target, &original);
            assert!(draft.get("source_plan").is_none());
            assert!(draft.get("previous_development_review").is_none());
        }
    }
}
