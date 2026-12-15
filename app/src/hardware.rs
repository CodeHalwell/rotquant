//! Local Qwen4 capacity estimates and a non-blocking view of the host counters.
use crate::{
    style::*,
    telemetry::{self, Sample},
};
use eframe::egui::{self, *};
use std::{
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const PERIOD: Duration = Duration::from_secs(3);
const MIN_CTX: u32 = 1_024;
const MAX_CTX: u32 = 131_072;
const WORKSPACE: u64 = 512 * MIB;
// 30 FP32 recurrent layers (state + convolution history), one PLE history.
const RECURRENT: u64 = 4 * (30 * (128 * 4096 + 3 * (4096 + 2 * 16 * 128)) + 3 * 3 * 4 * 2048);

fn package(release: &str) -> Option<u64> {
    match release {
        "12gb" => Some(11_994_454_509),
        "15gb" => Some(14_998_010_288),
        _ => None,
    }
}

fn kv(context: u32) -> u64 {
    // One causal slot. The patched server skips the auxiliary index up to its top-k.
    let cells = u64::from(context).next_multiple_of(256);
    let index = if cells > 2_048 { 128 + 256 } else { 0 };
    cells * 10 * 2 * (2 * (256 + 256) + index)
}

fn required(model: u64, context: u32) -> u64 {
    model + kv(context) + RECURRENT + WORKSPACE
}

fn best_fit(model: u64, available: u64, reserve: u64) -> Option<u32> {
    let budget = available.saturating_sub(reserve);
    (MIN_CTX..=MAX_CTX)
        .rev()
        .step_by(256)
        .find(|&ctx| required(model, ctx) <= budget)
}

fn gib(bytes: u64) -> String {
    if bytes > 0 && bytes < GIB / 20 {
        return "<0.1 GiB".into();
    }
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

fn percent(value: Option<f32>) -> String {
    value.map_or_else(|| "—".into(), |v| format!("{v:.0}%"))
}

fn reading_status(
    available: Option<u64>,
    need: u64,
    reserve: u64,
    live: bool,
) -> (String, Color32) {
    let Some(available) = available else {
        return ("RAM estimate unavailable".into(), MUTED);
    };
    // When the server is running, the available figure already includes its impact.
    if live {
        return (format!("{} available now", gib(available)), WHITE);
    }
    let total = need + reserve;
    if available >= total {
        (format!("{} spare", gib(available - total)), WHITE)
    } else {
        (format!("{} short", gib(total - available)), ERROR)
    }
}

type Mailbox = Arc<Mutex<Option<(Instant, Sample)>>>;

// One replaceable observation, even if the window stays hidden. Dropping the
// sole sender wakes the worker from either timed or paused sleep.
fn monitor(
    ctx: &Context,
    inbox: Mailbox,
    mut enabled: bool,
    sample: impl Fn() -> Sample + Send + 'static,
) -> std::io::Result<mpsc::Sender<bool>> {
    let (tx, rx) = mpsc::channel();
    let ctx = ctx.clone();
    std::thread::Builder::new()
        .name("hardware-sampler".into())
        .spawn(move || {
            loop {
                let result = sample();
                let Ok(mut slot) = inbox.lock() else { break };
                *slot = Some((Instant::now(), result));
                drop(slot);
                ctx.request_repaint();
                enabled = if enabled {
                    match rx.recv_timeout(PERIOD) {
                        Ok(next) => next,
                        Err(mpsc::RecvTimeoutError::Timeout) => true,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    let Ok(next) = rx.recv() else { break };
                    next
                };
            }
        })?;
    Ok(tx)
}

pub struct Capacity {
    context: u32,
    reserve_gib: u32,
    enabled: bool,
    worker: Option<mpsc::Sender<bool>>,
    inbox: Mailbox,
    last: Option<Instant>,
    sample: Sample,
    failed: bool,
}

impl Default for Capacity {
    fn default() -> Self {
        Self {
            context: 8192,
            reserve_gib: 2,
            enabled: true,
            worker: None,
            inbox: Default::default(),
            last: None,
            sample: Sample::default(),
            failed: false,
        }
    }
}

impl Capacity {
    fn poll(&mut self, ui: &Ui) {
        if self.worker.is_none() && !self.failed {
            self.worker = monitor(
                ui.ctx(),
                self.inbox.clone(),
                self.enabled,
                telemetry::sample,
            )
            .ok();
            self.failed = self.worker.is_none();
        }
        if let Ok(mut slot) = self.inbox.try_lock()
            && let Some((at, sample)) = slot.take()
        {
            self.sample = sample;
            self.last = Some(at);
        }
        if let Some(stamp) = self.last
            && let Some(delay) = (3 * PERIOD).checked_sub(stamp.elapsed())
        {
            ui.ctx().request_repaint_after(delay);
        }
    }

    fn fresh(&self) -> bool {
        !self.failed && self.last.is_some_and(|at| at.elapsed() < 3 * PERIOD)
    }

    pub fn controls(&mut self, ui: &mut egui::Ui, release: &str, live: bool) -> u32 {
        self.poll(ui);
        let Some(model) = package(release) else {
            ui.label(small("No memory profile for this model"));
            return self.context;
        };
        let available = self.sample.available.filter(|_| self.fresh());
        let reserve = u64::from(self.reserve_gib) * GIB;
        let fit = available.and_then(|free| best_fit(model, free, reserve));
        ui.horizontal_wrapped(|ui| {
            ui.label(bold("Context", 15., WHITE));
            ui.add_enabled(!live,
                Slider::new(&mut self.context, MIN_CTX..=MAX_CTX)
                    .logarithmic(true).step_by(256.).suffix(" tokens")
            ).on_disabled_hover_text("Stop the server to change its context.");
            if ui.add_enabled(!live && fit.is_some(), Button::new("Auto fit"))
                .on_hover_text("Use the largest context that leaves your System memory reserve.")
                .on_disabled_hover_text(if live { "Stop the server before resizing." }
                    else { "Requires a recent RAM reading and room for at least 1,024 tokens." })
                .clicked() && let Some(fit) = fit
            {
                self.context = fit;
            }
            let need = required(model, self.context);
            let (label, color) = reading_status(available, need, reserve, live);
            ui.label(mono(format!("Est. {} RAM   /   {label}", gib(need)), color)).on_hover_text(
                format!("{} model  ·  {:.2} MiB KV  ·  63 MiB state  ·  512 MiB workspace\n{} reserved for other use. Actual memory varies with the chat.",
                        gib(model), kv(self.context) as f64 / MIB as f64, gib(reserve))
            );
        });
        self.context
    }

    pub fn system(&mut self, ui: &mut egui::Ui) {
        self.poll(ui);
        card(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(bold("Device activity", 18., WHITE));
                let changed = ui.checkbox(&mut self.enabled, "Live updates").changed();
                if (ui.button("Refresh").clicked() || changed)
                    && self
                        .worker
                        .as_ref()
                        .is_none_or(|tx| tx.send(self.enabled).is_err())
                {
                    self.worker = None;
                    self.failed = false;
                    ui.ctx().request_repaint();
                }
                let status = if self.failed {
                    "Monitor unavailable".into()
                } else if let Some(at) = self.last {
                    format!("Sampled {}s ago", at.elapsed().as_secs())
                } else {
                    "Reading counters…".into()
                };
                ui.label(small(status));
            });
            ui.separator();
            ui.columns(2, |cols| {
                for (col, (name, metric)) in cols.iter_mut().zip([
                    ("CPU usage", self.sample.cpu),
                    ("GPU usage", self.sample.gpu),
                ]) {
                    col.label(small(name));
                    if let Some(value) = metric {
                        col.label(bold(percent(Some(value)), 23., WHITE));
                        col.add(
                            ProgressBar::new(value / 100.)
                                .fill(WHITE)
                                .desired_height(5.),
                        );
                    } else {
                        col.label(bold("Unavailable", 18., MUTED));
                    }
                }
            });
            ui.add_space(4.);
            ui.columns(2, |cols| {
                cols[0].label(small("Available RAM"));
                cols[0].label(bold(
                    self.sample
                        .available
                        .map_or_else(|| "Unavailable".into(), gib),
                    22.,
                    WHITE,
                ));
                if let Some(total) = self.sample.total {
                    cols[0].label(small(format!("{} installed", gib(total))));
                }
                cols[1].label(small("Free disk space"));
                cols[1].label(bold(
                    self.sample
                        .disk_free
                        .map_or_else(|| "Unavailable".into(), gib),
                    22.,
                    WHITE,
                ));
                cols[1].label(small("Project volume"));
            });
        });
        card(ui, |ui| {
            ui.label(bold("Local inference", 18., WHITE));
            ui.horizontal_wrapped(|ui| {
                ui.label("RAM reserve");
                ui.add(Slider::new(&mut self.reserve_gib, 0..=64).suffix(" GiB"));
                if ui.small_button("Reset").clicked() {
                    self.reserve_gib = 2;
                }
            });
            ui.label(small("Auto fit leaves this much RAM for other activity and chat history. CPU and Metal share memory on Apple Silicon."));
            ui.separator();
            ui.label(mono(
                format!(
                    "QWEN4  /  {} TOKENS  /  {:.2} MiB KV",
                    self.context,
                    kv(self.context) as f64 / MIB as f64
                ),
                MUTED,
            ));
            ui.columns(2, |cols| {
                for (col, release) in cols.iter_mut().zip(["12gb", "15gb"]) {
                    let model = package(release).unwrap();
                    col.label(bold(
                        format!("{} estimated RAM", gib(required(model, self.context))),
                        16.,
                        WHITE,
                    ));
                    col.label(small(format!("{:.3} GB download", model as f64 / 1e9)));
                }
            });
            ui.label(small("Includes the n-gram table, recurrent state and a workspace allowance. Additional prompt caches and setup files vary. Downloads may use a different volume."));
        });
    }

    pub fn summary(&mut self, ui: &mut egui::Ui) {
        self.poll(ui);
        let (rect, _) =
            ui.allocate_exact_size(vec2(ui.available_width().min(170.), 65.), Sense::hover());
        let p = ui.painter();
        let label = |x, y, text: String| {
            p.text(
                rect.min + vec2(x, y),
                Align2::LEFT_TOP,
                text,
                FontId::monospace(12.),
                MUTED,
            );
        };
        if !self.enabled || !self.fresh() {
            label(
                0.,
                12.,
                if !self.enabled {
                    "Monitor paused"
                } else if self.last.is_none() && !self.failed {
                    "Reading counters…"
                } else {
                    "Monitor unavailable"
                }
                .into(),
            );
            return;
        }
        let width = (rect.width() - 14.) * 0.5;
        for (x, name, value) in [
            (0., "CPU", self.sample.cpu),
            (width + 14., "GPU", self.sample.gpu),
        ] {
            label(x, 3., format!("{name} {}", percent(value)));
            if let Some(v) = value {
                let origin = rect.min + vec2(x, 23.);
                p.rect_filled(Rect::from_min_size(origin, vec2(width, 4.)), 2., BORDER);
                p.rect_filled(
                    Rect::from_min_size(origin, vec2(width * v / 100., 4.)),
                    2.,
                    WHITE,
                );
            }
        }
        label(
            0.,
            39.,
            self.sample.available.map_or_else(
                || "RAM unavailable".into(),
                |v| format!("RAM {} free", gib(v)),
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_slot_cache_tracks_the_indexer_and_alignment() {
        assert_eq!(RECURRENT, 66_158_592);
        assert_eq!(kv(512), 10 * MIB);
        assert_eq!(kv(2048), 40 * MIB);
        assert_eq!(kv(2049), 2304 * 28_160);
        assert_eq!(kv(8192), 220 * MIB);
        assert_eq!(kv(MAX_CTX), 3520 * MIB);
        assert_eq!(kv(1_048_576), 27 * GIB + 512 * MIB);
    }

    #[test]
    fn auto_fit_honours_every_boundary_and_the_reserve() {
        assert!(package("other").is_none());
        for id in ["12gb", "15gb"] {
            let model = package(id).unwrap();
            let reserve = 2 * GIB;
            assert_eq!(best_fit(model, 0, reserve), None);
            assert_eq!(best_fit(model, 64 * GIB, reserve), Some(MAX_CTX));
            for ctx in (MIN_CTX..=MAX_CTX).step_by(256) {
                let needed = required(model, ctx) + reserve;
                assert_eq!(best_fit(model, needed, reserve), Some(ctx));
                assert_eq!(
                    best_fit(model, needed - 1, reserve),
                    (ctx > MIN_CTX).then_some(ctx - 256)
                );
            }
        }
    }

    #[test]
    fn running_model_is_already_counted_and_absent_data_stays_absent() {
        let need = required(package("12gb").unwrap(), 8192);
        assert_eq!(
            reading_status(Some(GIB), need, 2 * GIB, true),
            ("1.0 GiB available now".to_owned(), WHITE)
        );
        assert_eq!(reading_status(Some(GIB), need, 2 * GIB, false).1, ERROR);
        assert!(
            reading_status(None, need, 2 * GIB, false)
                .0
                .contains("unavailable")
        );
        assert_ne!(percent(None), percent(Some(0.)));
        let mut capacity = Capacity::default();
        assert_eq!(capacity.context, 8192);
        assert!(!capacity.fresh());
        capacity.last = Some(Instant::now() - PERIOD * 4);
        assert!(!capacity.fresh());
    }

    #[test]
    fn paused_worker_takes_manual_readings_then_exits_on_disconnect() {
        let (pulse, reads) = mpsc::channel();
        let tx = monitor(&Context::default(), Default::default(), false, move || {
            pulse.send(()).unwrap();
            Sample::default()
        })
        .unwrap();
        let timeout = Duration::from_secs(1);
        reads.recv_timeout(timeout).unwrap();
        tx.send(false).unwrap();
        reads.recv_timeout(timeout).unwrap();
        drop(tx);
        assert_eq!(
            reads.recv_timeout(timeout),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn panels_render_in_a_narrow_workspace_without_live_probes() {
        let ctx = Context::default();
        configure(&ctx);
        let (tx, _rx) = mpsc::channel();
        let mut capacity = Capacity {
            worker: Some(tx),
            last: Some(Instant::now()),
            sample: Sample {
                available: Some(18 * GIB),
                cpu: Some(92.),
                ..Default::default()
            },
            ..Default::default()
        };
        let _ = ctx.run(RawInput::default(), |ctx| {
            CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(590.);
                    let block = ui.scope(|ui| capacity.summary(ui));
                    assert!(
                        block.response.rect.width() <= 170. && block.response.rect.height() <= 70.
                    );
                    assert_eq!(capacity.controls(ui, "12gb", false), 8192);
                    assert_eq!(capacity.controls(ui, "15gb", true), 8192);
                    capacity.system(ui);
                    assert!(ui.min_rect().width() <= 591., "{:?}", ui.min_rect());
                });
            });
        });
    }
}
