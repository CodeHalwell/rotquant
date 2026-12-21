//! Read-only comparisons. Refresh is explicit so a render never scans the results tree.
mod receipts;

use crate::style::{ERROR, MUTED, WHITE, bold, card, mono, small};
use eframe::egui::{self, Color32, Ui};
use receipts::{Development, Earlier, Evidence, Fresh, LIMIT, Release, Score};
use std::path::{Path, PathBuf};

#[derive(Default)]
pub struct Fidelity {
    loaded: Option<(PathBuf, Evidence)>,
}

const AMBER: Color32 = Color32::from_rgb(245, 193, 92);
const MINT: Color32 = Color32::from_rgb(113, 216, 179);

fn heading(ui: &mut Ui, title: &str, label: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(bold(title, 19., WHITE));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            egui::Frame::new()
                .inner_margin(egui::Margin::symmetric(10, 4))
                .corner_radius(10)
                .fill(color.gamma_multiply(0.09))
                .show(ui, |ui| {
                    ui.label(bold(label, 13., color));
                });
        });
    });
}

fn unavailable<T>(ui: &mut Ui, label: &str, state: &Result<Option<T>, &'static str>, status: &str) {
    if let Err(reason) = state {
        heading(ui, label, "Receipt unavailable", ERROR);
        ui.label(small(*reason));
    } else {
        heading(ui, label, status, MUTED);
    }
}

fn gate(score: &Score) -> (&'static str, Color32) {
    if score.delta >= LIMIT {
        ("Target missed", ERROR)
    } else if score.upper >= LIMIT {
        ("Below 2% · unconfirmed", AMBER)
    } else {
        ("Confirmed below 2%", MINT)
    }
}

// One shared percentage axis per receipt. The interval is two-sided. The
// separate one-sided upper limit decides the gate with the point estimate.
fn interval(ui: &mut Ui, s: &Score, color: Color32) {
    let [lo, hi] = s.ci;
    let start = lo.min(s.delta).min(0.) - 0.25;
    let end = hi.max(s.delta).max(LIMIT) + 0.25;
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.), egui::Sense::hover());
    let point = |v: f64| {
        egui::pos2(
            rect.left() + rect.width() * ((v - start) / (end - start)) as f32,
            rect.center().y,
        )
    };
    let p = ui.painter();
    let tick = egui::vec2(0., 7.);
    p.line_segment(
        [rect.left_center(), rect.right_center()],
        (1., crate::style::BORDER),
    );
    for x in [point(0.), point(LIMIT)] {
        p.line_segment([x - tick, x + tick], (1., MUTED));
    }
    p.line_segment([point(lo), point(hi)], (4., color.gamma_multiply(0.7)));
    p.circle_filled(point(s.delta), 5., color);
    ui.horizontal_wrapped(|ui| {
        ui.label(small(format!("95% interval   {lo:+.2}% to {hi:+.2}%")));
        ui.label(small(format!(
            "·   One-sided upper bound   {:+.3}%   ·   Target < +2%",
            s.upper
        )))
        .on_hover_text("The one-sided 95% upper bound and the estimate must both be below +2%.");
    });
}

fn why_changed(ui: &mut Ui, old: &Earlier, r: &Fresh) {
    let new = &r.candidate;
    let before = if old.metal {
        "14 Dec · Metal"
    } else {
        "14 Dec · T4"
    };
    let after = if r.t4 {
        "15 Dec · T4"
    } else {
        "15 Dec · CUDA"
    };
    egui::Grid::new("history")
        .spacing([12., 4.])
        .show(ui, |ui| {
            for field in ["Release run", "Docs", "BF16 PPL", "Release PPL", "vs BF16"] {
                ui.label(small(field));
            }
            ui.end_row();
            for (title, docs, teacher, ppl, delta) in [
                (before, old.docs, old.teacher, old.ppl, old.delta),
                (after, 512, r.teacher, new.metrics.ppl, new.delta),
            ] {
                ui.label(title);
                ui.label(docs.to_string());
                ui.label(format!("{teacher:.4}"));
                ui.label(format!("{ppl:.4}"));
                ui.label(format!("{delta:+.3}%"));
                ui.end_row();
            }
        });
    ui.label(small(if r.t4 {
        "The checkpoint stayed the same. Each sample has its own BF16 baseline measured on a T4."
    } else {
        "The checkpoint stayed the same. Each sample has its own BF16 baseline."
    }));
    ui.label(small(format!(
        "The release had lower loss than BF16 on {}/{} documents earlier and {}/512 now. PPL also depends on how large the gains and losses were.",
        old.lower_loss, old.docs, new.lower_loss
    )));
    if old.metal {
        ui.label(small("Both the documents and hardware changed. These runs cannot isolate the effect of switching from Metal to CUDA."));
        let [lo, hi] = old.ci;
        if lo <= 0. && hi >= 0. {
            ui.label(small(format!(
                "The earlier 95% interval ({lo:+.3}% to {hi:+.3}%) included zero, so that sample did not establish an improvement over BF16."
            )));
        }
    } else {
        ui.label(small(format!(
            "The samples differ. The earlier target applied to the estimate alone. Confirmation now also requires the one-sided 95% upper bound ({:+.3}%) to stay below +2%.",
            new.upper
        )));
    }
}

fn comparison(
    ui: &mut Ui,
    release: &Release,
    r: &Fresh,
    earlier: &Result<Option<Earlier>, &'static str>,
) {
    let (status, color) = gate(&r.candidate);
    heading(ui, &format!("{} release", release.label), status, color);
    ui.label(small(format!(
        "{:.3} GB    ·    Teacher PPL  {:.4}    ·    512 documents    ·    Set {}",
        release.bytes as f64 / 1e9,
        r.teacher,
        &r.records[..8]
    )))
    .on_hover_text(&r.records);
    let spacing = (ui.available_width() * 0.045).clamp(10., 52.);
    egui::Grid::new("scores")
        .spacing([spacing, 4.])
        .show(ui, |ui| {
            for label in ["Checkpoint", "PPL", "vs teacher", "KL (nats)", "Top-1"] {
                ui.label(small(label));
            }
            ui.end_row();
            for (name, entry, highlight) in [
                ("RotQuant", Some(&r.candidate), true),
                ("Stock UD-IQ1_S", r.controls[0].as_ref(), false),
                ("Uncalibrated", r.controls[1].as_ref(), false),
            ] {
                if let Some(s) = entry {
                    let m = s.metrics;
                    for text in [
                        name.to_owned(),
                        format!("{:.4}", m.ppl),
                        format!("{:+.3}%", s.delta),
                        format!("{:.4}", m.kl),
                        format!("{:.2}%", m.top1 * 100.),
                    ] {
                        ui.label(if highlight {
                            bold(text, 16., WHITE)
                        } else {
                            small(text)
                        });
                    }
                } else {
                    ui.label(small(name));
                    ui.label(small("Unscored"));
                }
                ui.end_row();
            }
        });
    interval(ui, &r.candidate, color);
    if !matches!(earlier, Ok(None)) {
        ui.collapsing("Why did the score change?", |ui| match earlier {
            Ok(Some(old)) if old.records != r.records => why_changed(ui, old, r),
            Err(reason) => {
                ui.label(small(format!("Earlier comparison unavailable. {reason}.")));
            }
            _ => {
                ui.label(small("Both receipts reference the same document set."));
            }
        });
    }
    ui.collapsing("How to read these scores", |ui| {
        ui.label(small("PPL is perplexity. Lower PPL and KL are better. Higher top-1 agreement means more next-token predictions match the teacher."));
        ui.label(small(format!(
            "The top 64 teacher tokens cover {:.2}% of probability. Grouping the rest together gives a lower bound on full KL. The teacher used BF16 weights and FP32 computation.",
            r.mass * 100.
        )));
        ui.label(small(format!(
            "95% intervals    KL {:.4} to {:.4} nats    ·    Top-1 {:.2}% to {:.2}%",
            r.kl_ci[0], r.kl_ci[1], r.top1_ci[0] * 100., r.top1_ci[1] * 100.
        )));
        ui.label(small("The line shows the paired 95% PPL interval. Ticks mark zero and +2%. Confirmation uses the one-sided 95% upper bound."));
        ui.label(mono(format!("{} bytes  ·  65,024 targets  ·  manifest {}",release.bytes,&release.manifest[..12]), MUTED))
            .on_hover_text(release.manifest);
    });
}

fn advisory(ui: &mut Ui, run: &Development) {
    let outcome = if run.passed() {
        "Development check passed"
    } else if run.check.is_some() {
        "Development check failed"
    } else {
        "Release retained"
    };
    heading(ui, "12 GB distillation", outcome, MUTED);
    if let Some(pair) = run.check {
        ui.label(small(format!(
            "{}   ·   Same size   ·   Changes vs the release",
            run.selected
        )));
        egui::Grid::new("development")
            .spacing([18., 4.])
            .show(ui, |ui| {
                for label in ["Stage", "PPL", "Full KL (nats)", "Top-1"] {
                    ui.label(small(label));
                }
                ui.end_row();
                for (stage, [before, after]) in [
                    ("Selection · 31 docs", run.selection),
                    ("Check · 64 docs", pair),
                ] {
                    ui.label(stage);
                    ui.label(format!("{:+.4}%", (after.ppl / before.ppl - 1.) * 100.));
                    ui.label(format!("{:+.5}", after.kl - before.kl));
                    ui.label(format!("{:+.3} pp", (after.top1 - before.top1) * 100.));
                    ui.end_row();
                }
            });
        ui.label(small(
            "Development only. A new holdout is needed to confirm a same-size improvement.",
        ));
    } else {
        ui.label(small(format!(
            "On 31 development documents, {} of 12 variants lowered teacher KL and {} lowered perplexity. None met all three criteria. The second check did not run.",
            run.lower_kl, run.lower_ppl
        )));
    }
}

impl Fidelity {
    pub fn show(&mut self, ui: &mut Ui, root: &Path) {
        let refresh = ui
            .horizontal(|ui| {
                ui.label(small("Qwen4-35B-A3B   /   15 Dec 2026"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.button("Refresh").clicked()
                })
                .inner
            })
            .inner;
        if refresh || self.loaded.as_ref().is_none_or(|(dir, _)| dir != root) {
            self.loaded = Some((root.to_owned(), Evidence::load(root)));
        }
        let Some((_, evidence)) = &self.loaded else {
            return;
        };
        ui.label(small(evidence.cohorts()));
        for (i, release) in Release::ALL.iter().enumerate() {
            ui.push_id(release.label, |ui| {
                card(ui, |ui| match &evidence.releases[i] {
                    Ok(Some(result)) => comparison(ui, release, result, &evidence.earlier[i]),
                    state => unavailable(ui, release.label, state, "Awaiting evaluation receipt"),
                })
            });
        }
        card(ui, |ui| match &evidence.development {
            Ok(Some(run)) => advisory(ui, run),
            state => {
                unavailable(ui, "12 GB distillation", state, "No development report yet");
                ui.label(small("This experiment changes the output calibration while keeping the model size fixed."));
            }
        });
    }
}

#[test]
fn narrow_panel_preserves_cached_results_between_frames() {
    let ctx = egui::Context::default();
    crate::style::configure(&ctx);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut view = Fidelity::default();
    for i in 0..3 {
        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(550.);
                    view.show(ui, root);
                    assert!(ui.min_rect().width() <= 551., "{:?}", ui.min_rect());
                });
            });
        });
        let cache = &mut view.loaded.as_mut().unwrap().1;
        if i > 0 {
            assert!(matches!(cache.releases[1], Err("Test reading")));
        }
        cache.releases[1] = Err("Test reading");
    }
}

#[test]
fn both_earlier_comparisons_fit_the_narrow_panel() {
    let ctx = egui::Context::default();
    crate::style::configure(&ctx);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let reports = Evidence::load(root);
    for _ in 0..2 {
        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                for (i, entry) in reports.earlier.iter().enumerate() {
                    ui.push_id(i, |ui| {
                        ui.set_max_width(480.);
                        let old = entry.as_ref().unwrap().as_ref().unwrap();
                        let current = reports.releases[i].as_ref().unwrap().as_ref().unwrap();
                        why_changed(ui, old, current);
                        assert!(ui.min_rect().width() <= 481., "{:?}", ui.min_rect());
                    });
                }
            });
        });
    }
}
