//! Colab readings belong to one session and destination. Changing either
//! clears the snapshot and disarms polling, including during a slow check.
use crate::{
    engine::{Colab, DRIVE, Engine, Kind, Volume},
    style::*,
};
use eframe::egui::*;
use serde::Deserialize;
use serde_json::Value;
use std::time::{Duration, Instant};

const EVERY: Duration = Duration::from_secs(60);

#[derive(Deserialize)]
struct Reading {
    session: String,
    volume: Option<String>,
    mounted: bool,
    #[serde(default)]
    drive_mount_busy: bool,
    free_bytes: Option<u64>,
    total_bytes: Option<u64>,
    local_free_bytes: Option<u64>,
    local_total_bytes: Option<u64>,
    message: Option<String>,
    gpu_free_bytes: Option<u64>,
    gpu_total_bytes: Option<u64>,
    device: Option<String>,
}

#[derive(PartialEq, Eq)]
struct Target(String, Option<String>);

impl Target {
    fn new(cloud: &Colab) -> Result<Self, String> {
        Ok(Self(
            cloud.existing_session()?.into(),
            cloud.volume_path()?.map(str::to_owned),
        ))
    }
}

#[derive(Default)]
pub struct Storage {
    target: Option<Target>,
    response: Option<Reading>,
    reading: Option<(Instant, Reading)>,
    error: Option<String>,
    auto: bool,
    setup: bool,
}

impl Storage {
    fn select(&mut self, target: Option<Target>) {
        if self.target != target {
            *self = Self {
                target,
                ..Self::default()
            };
        }
    }

    pub fn record(&mut self, value: Value) {
        self.response = serde_json::from_value::<Reading>(value).ok().filter(|r| {
            self.target
                .as_ref()
                .is_some_and(|target| r.session == target.0 && r.volume == target.1)
        });
    }

    pub fn finish(&mut self, ok: bool, message: &str) {
        let response = self.response.take();
        if self.target.is_none() {
            return;
        }
        if ok && let Some(r) = response {
            self.reading = Some((Instant::now(), r));
            self.error = None;
            self.setup = false;
        } else {
            self.auto = false;
            self.reading = None;
            self.error = Some(if ok {
                "No matching storage reading. Check this session again.".into()
            } else {
                format!("Storage unavailable. {message}. See Activity for details.")
            });
        }
    }

    fn drive(&mut self, ui: &mut Ui, cloud: &Colab, engine: &mut Engine, idle: bool) {
        ui.label(mono(DRIVE, MUTED));
        if let Some((_, reading)) = &self.reading {
            if reading.mounted {
                return;
            }
            if reading.drive_mount_busy {
                ui.colored_label(
                    ERROR,
                    "Drive or its mount point is in use. Check the existing mount on Colab.",
                );
                return;
            }
        }
        ui.label(small("Mounting gives this Colab runtime access to your Google Drive. Approve access in Terminal, then return here and check storage."));
        ui.horizontal_wrapped(|ui| {
            #[cfg(target_os = "macos")]
            if ui
                .add_enabled(idle, Button::new("Mount Google Drive"))
                .clicked()
            {
                match engine.mount_drive(cloud) {
                    Ok(()) => {
                        ui.ctx().request_repaint();
                        self.setup = true;
                        self.auto = false;
                        self.reading = None;
                        self.error = None;
                    }
                    Err(e) => self.error = Some(e),
                }
            }
            if ui
                .add_enabled(idle, Button::new("Copy Terminal command"))
                .clicked()
            {
                match engine.mount_line(cloud) {
                    Ok(line) => ui.ctx().copy_text(line),
                    Err(e) => self.error = Some(e),
                }
            }
        });
        if self.setup {
            ui.label(small(
                "After setup, click Check storage to verify the mount.",
            ));
        }
    }

    pub fn show(&mut self, ui: &mut Ui, cloud: &mut Colab, engine: &mut Engine, accent: Color32) {
        if !cloud.enabled || cloud.new_gpu.is_some() {
            self.select(None);
            return;
        }
        let checking = engine.active(Kind::Storage);
        let opening = engine.active(Kind::Mount);
        let idle = !checking && !opening;
        let running = engine.active(Kind::Job);
        ui.add_enabled_ui(idle && !running, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(small("Results archive"));
                ui.add_enabled_ui(cloud.volume_model.is_none(), |ui| {
                    ui.selectable_value(&mut cloud.volume, Volume::Runtime, "Runtime disk");
                })
                .response
                .on_disabled_hover_text("Deselect Use mounted model to switch to runtime storage.");
                ui.selectable_value(&mut cloud.volume, Volume::Drive, "Google Drive");
                if ui
                    .selectable_label(matches!(cloud.volume, Volume::Custom(_)), "Custom mount")
                    .clicked()
                    && !matches!(cloud.volume, Volume::Custom(_))
                {
                    cloud.volume = Volume::Custom(String::new());
                }
            });
            if let Volume::Custom(path) = &mut cloud.volume {
                ui.add(
                    TextEdit::singleline(path)
                        .hint_text("/mnt/data/rotquant")
                        .desired_width(f32::INFINITY)
                        .margin(Margin::symmetric(10, 7)),
                );
                ui.label(small(
                    "Use a folder under a real /mnt or /content mount on this session.",
                ));
            }
        });
        let target = Target::new(cloud);
        if !cloud.session.trim().is_empty()
            && let Err(e) = &target
        {
            ui.colored_label(ERROR, e);
        }
        self.select(target.ok());
        let ready = self.target.is_some() && idle;
        if cloud.volume == Volume::Drive {
            self.drive(ui, cloud, engine, ready && !running);
        }
        let mut check = false;
        ui.horizontal_wrapped(|ui| {
            check = ui
                .add_enabled(ready, Button::new("Check storage"))
                .clicked();
            if checking || opening {
                ui.spinner();
                ui.label(small(if opening {
                    "Opening Terminal"
                } else {
                    "Checking storage"
                }));
                ui.ctx().request_repaint_after(Duration::from_millis(180));
            }
            if let Some((stamp, reading)) = &self.reading {
                ui.checkbox(&mut self.auto, "Refresh every minute")
                    .on_hover_text(
                        "Check while this page is visible. Refresh never requests a mount.",
                    );
                ui.label(small(format!(
                    "{} · checked {}s ago",
                    reading.session,
                    stamp.elapsed().as_secs()
                )));
                ui.ctx().request_repaint_after(Duration::from_secs(1));
                check |= self.auto && stamp.elapsed() >= EVERY;
            }
        });
        if ready && check {
            self.error = None;
            self.response = None;
            if let Err(e) = engine.check_storage(cloud) {
                self.finish(false, &e);
            } else {
                ui.ctx().request_repaint();
            }
        }
        if let Some(e) = &self.error {
            ui.colored_label(ERROR, e);
        }
        if let Some((_, r)) = &self.reading {
            meter(
                ui,
                "Runtime disk",
                r.local_free_bytes,
                r.local_total_bytes,
                accent,
            );
            if r.volume.is_some() {
                if r.mounted {
                    meter(ui, "Mounted volume", r.free_bytes, r.total_bytes, accent);
                } else {
                    ui.colored_label(ERROR, "Volume not mounted on this runtime.");
                }
            }
            meter(
                ui,
                r.device.as_deref().unwrap_or("GPU memory"),
                r.gpu_free_bytes,
                r.gpu_total_bytes,
                accent,
            );
            if let Some(message) = r.message.as_deref().filter(|s| !s.is_empty()) {
                ui.label(small(message));
            }
        }
    }
}

fn capacity(free: Option<u64>, total: Option<u64>) -> Option<(f32, String)> {
    let (free, total) = (free?, total?);
    if total == 0 || free > total {
        return None;
    }
    let label = format!(
        "{:.1} GB free of {:.1} GB",
        free as f64 / 1e9,
        total as f64 / 1e9
    );
    Some(((total - free) as f32 / total as f32, label))
}

fn meter(ui: &mut Ui, name: &str, free: Option<u64>, total: Option<u64>, accent: Color32) {
    ui.horizontal_wrapped(|ui| {
        ui.add_sized(
            [144., 23.],
            Label::new(small(name)).truncate().halign(Align::Min),
        )
        .on_hover_text(name);
        if let Some((used, label)) = capacity(free, total) {
            let width = (ui.available_width() - 248.).clamp(72., 350.);
            ui.add(
                ProgressBar::new(used)
                    .desired_width(width)
                    .desired_height(7.)
                    .fill(if used > 0.9 { ERROR } else { accent }),
            )
            .on_hover_text(format!("{:.0}% used", used * 100.));
            ui.label(mono(label, WHITE));
        } else {
            ui.label(small("Capacity unavailable"));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn drive() -> Target {
        Target("session".into(), Some(DRIVE.into()))
    }

    #[test]
    fn readings_follow_the_session_and_volume_and_clear_on_failure() {
        let mut state = Storage::default();
        state.select(Some(drive()));
        let reply = json!({
            "session":"session","volume":DRIVE,"mounted":true,
            "free_bytes":6,"total_bytes":10,"device":"T4",
            "gpu_free_bytes":7,"gpu_total_bytes":11,
            "local_free_bytes":20,"local_total_bytes":30,
        });
        state.record(reply.clone());
        assert!(state.reading.is_none());
        state.finish(true, "");
        let reading = &state.reading.as_ref().unwrap().1;
        assert!(reading.mounted);
        assert_eq!(reading.gpu_free_bytes, Some(7));
        assert_eq!(reading.local_free_bytes, Some(20));
        assert_eq!(reading.free_bytes, Some(6));

        state.auto = true;
        state.select(Some(Target("session".into(), None)));
        assert!(!state.auto && state.reading.is_none());
        state.record(reply.clone());
        state.finish(true, "");
        assert!(state.reading.is_none() && state.error.is_some());
        state.select(Some(drive()));
        state.record(reply.clone());
        state.select(Some(Target("new".into(), Some(DRIVE.into()))));
        state.finish(true, "");
        assert!(state.reading.is_none());
        state.select(Some(drive()));
        state.record(reply);
        state.finish(false, "Stopped");
        assert!(state.reading.is_none() && state.error.is_some());
    }

    #[test]
    fn temporary_storage_is_valid_without_a_mounted_volume_or_gpu() {
        let mut storage = Storage::default();
        storage.select(Some(Target("test".into(), None)));
        storage.record(json!({"session":"test","mounted":false,"volume":null,
            "local_free_bytes":0,"local_total_bytes":10_000_000_000_u64}));
        storage.finish(true, "");
        let r = &storage.reading.unwrap().1;
        assert!(r.volume.is_none() && !r.mounted);
        assert_eq!(
            capacity(r.local_free_bytes, r.local_total_bytes).unwrap().0,
            1.
        );
        assert_eq!(capacity(r.gpu_free_bytes, r.gpu_total_bytes), None);
        assert_eq!(capacity(Some(1), Some(0)), None);
        assert_eq!(capacity(Some(5), Some(4)), None);
        assert_eq!(
            capacity(Some(1_000_000_000), Some(4_000_000_000)).unwrap(),
            (0.75, "1.0 GB free of 4.0 GB".into())
        );
    }
}
