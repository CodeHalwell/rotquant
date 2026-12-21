//! Reconcile one local launch with the pinned llama.cpp startup diagnostics.
use super::*;

#[derive(PartialEq)]
struct Buffer {
    kind: &'static str,
    device: String,
    mib: f64,
}

// Only retain the numeric fields and hardware labels. Never retain arbitrary
// server messages, paths or prompts in a memory report.
fn backend(device: &str) -> Option<&'static str> {
    let name = device.strip_suffix("_Mapped").unwrap_or(device);
    if matches!(name, "CPU" | "CPU_REPACK" | "CUDA_Host" | "Metal_Host") {
        return Some("CPU");
    }
    match name.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "MTL" | "Metal" => Some("Metal"),
        "CUDA" => Some("CUDA"),
        _ => None,
    }
}

fn buffer(line: &str) -> Option<Buffer> {
    let (prefix, value) = line.split_once("buffer size")?;
    let mut fields = prefix.split_ascii_whitespace().rev();
    let kind = match fields.next()? {
        "KV" => "KV",
        "RS" => "RS",
        "model" => "model",
        "compute" => "compute",
        "output" => "output",
        _ => return None,
    };
    let device = fields.next()?;
    backend(device)?;
    let number = value
        .trim()
        .strip_prefix('=')?
        .trim()
        .strip_suffix("MiB")?
        .trim();
    let mib = number.parse::<f64>().ok()?;
    if !mib.is_finite() || mib < 0. || device.len() > 24 {
        return None;
    }
    Some(Buffer {
        kind,
        device: device.into(),
        mib,
    })
}

fn field(line: &str, name: &str) -> Option<u32> {
    line.split_once(name)?
        .1
        .trim_start()
        .strip_prefix('=')?
        .split([',', ' '])
        .find(|s| !s.is_empty())?
        .parse()
        .ok()
        .filter(|n| *n > 0)
}

#[derive(Default)]
pub(super) struct Launch {
    release: String,
    pub(super) external: Option<Info>,
    context: u32,
    before: Option<u64>,
    pub(super) after: Option<u64>,
    pub(super) ready: bool,
    slot: Option<u32>,
    n_ctx: Option<u32>,
    offload: Option<(u32, u32)>,
    device: Option<String>,
    buffers: Vec<Buffer>,
}

impl Launch {
    pub(super) fn new(release: &str, context: u32, before: Option<u64>) -> Self {
        Self {
            release: release.into(),
            context,
            before,
            ..Self::default()
        }
    }

    pub(super) fn observe(&mut self, line: &str) {
        if self.release == glimmer::ID && line.starts_with("Glimmer ready") {
            self.n_ctx = field(line, "n_ctx");
            return;
        }
        if line.contains("load_model:")
            && line.contains("initializing,")
            && let Some(ctx) = field(line, "n_ctx_slot")
        {
            self.slot = Some(ctx);
        } else if line.contains("llama_context:")
            && let Some(ctx) = field(line, "n_ctx")
        {
            self.n_ctx = Some(ctx);
        } else if let Some((_, rest)) = line.split_once("offloaded ")
            && let Some(counts) = rest.strip_suffix(" layers to GPU")
            && let Some((left, right)) = counts.split_once('/')
            && let (Ok(n), Ok(total)) = (left.parse(), right.parse())
            && total > 0
            && n <= total
            && self.offload.is_none_or(|(_, old)| total >= old)
        {
            self.offload = Some((n, total));
        } else if line.contains("GPU name:") || line.contains("using device ") {
            if let Some((_, tail)) = line.split_once("MTL0 (")
                && let Some((name, _)) = tail.split_once(')')
                && (1..=64).contains(&name.len())
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || " .-".contains(c))
            {
                self.device = Some(name.into());
            }
        } else if self.buffers.len() < 32
            && let Some(entry) = buffer(line)
        {
            // A single Qwen4 slot can have two KV banks on one device. A
            // repeated diagnostic or the teardown summary adds no allocation.
            if !self.buffers.contains(&entry) {
                self.buffers.push(entry);
            }
        }
    }

    fn placement(&self) -> String {
        let gpu = self
            .buffers
            .iter()
            .filter(|b| b.mib > 0.)
            .filter_map(|b| backend(&b.device))
            .find(|&name| name != "CPU");
        let mut view = match (gpu, &self.device) {
            (Some("Metal"), Some(name)) => format!("Metal · {name}"),
            (Some(name), _) => name.into(),
            _ if self.offload.is_some_and(|(n, _)| n == 0) => "CPU".into(),
            _ if self.offload.is_some() => "GPU".into(),
            _ if self.buffers.iter().any(|b| b.kind == "model") => "CPU mapping".into(),
            _ => "Placement unavailable".into(),
        };
        if let Some((n, total)) = self.offload {
            view.push_str(&format!(" · {n}/{total} layers on GPU"));
        }
        view
    }

    fn sizes(&self, kind: &str) -> String {
        let labels: Vec<_> = self
            .buffers
            .iter()
            .filter(|b| b.kind == kind)
            .map(|b| format!("{:.2} MiB {}", b.mib, b.device))
            .collect();
        match labels.len() {
            0 => "Unreported".into(),
            // The CPU and Metal weight mappings may cover some of the
            // same pages. Only add disjoint allocations within one category.
            1 => labels.join(""),
            _ if kind == "model" => labels.join(" · "),
            _ => {
                let total: f64 = self
                    .buffers
                    .iter()
                    .filter(|b| b.kind == kind)
                    .map(|b| b.mib)
                    .sum();
                format!("{total:.2} MiB ({})", labels.join(" + "))
            }
        }
    }

    fn change(&self) -> String {
        match (self.before, self.after) {
            (Some(before), Some(after)) => format!(
                "{:+.2} GiB system use",
                (before as f64 - after as f64) / GIB as f64
            ),
            _ if !self.ready => "Waiting for server".into(),
            (None, _) => "Pre-load RAM unavailable".into(),
            _ => "Post-load RAM unavailable".into(),
        }
    }

    pub(super) fn summary(&self) -> String {
        let phase = if self.ready { "Ready" } else { "Loading" };
        let actual = self
            .slot
            .or(self.n_ctx)
            .map_or_else(|| "Context unreported".into(), |n| format!("{n} tokens"));
        format!(
            "{phase}    /    {}    /    {actual}    /    {}",
            self.placement(),
            self.change()
        )
    }

    pub(super) fn panel(&self, ui: &mut Ui, current: Option<u64>, status: &str) {
        let heading = if self.ready {
            "Server ready"
        } else {
            "Server loading"
        };
        ui.label(bold(
            format!("{heading}  /  {}", self.release.to_uppercase()),
            18.,
            WHITE,
        ));
        ui.label(small(self.placement()));
        let (plan, cache, total) = match &self.external {
            Some(info) => (
                Some(info.bytes),
                info.kv_bytes(self.context),
                generic_required(info, self.context),
            ),
            None if self.release == glimmer::ID => (
                Some(glimmer::PACKAGE),
                Some(glimmer::kv(self.context)),
                Some(glimmer::required(self.context)),
            ),
            None => (
                package(&self.release),
                Some(kv(self.context)),
                package(&self.release).map(|n| required(n, self.context)),
            ),
        };
        let predicted = total.map_or_else(
            || "Estimate unavailable".into(),
            |size| format!("{} estimated", gib(size)),
        );
        let reading = |x: Option<u64>| x.map_or_else(|| "Unavailable".into(), gib);
        ui.separator();
        ui.label(bold(
            format!("{predicted}    /    {}", self.change()),
            16.,
            WHITE,
        ));
        ui.label(small(format!(
            "Available RAM    {} before launch    ·    {} after load    ·    {} now",
            reading(self.before),
            reading(self.after),
            reading(current)
        )));
        if self.ready && current.is_none() {
            ui.label(small(status));
        }
        ui.label(small(
            "The change in system use includes other apps and reclaimable pages.",
        ));
        ui.separator();
        let context = self.slot.or(self.n_ctx);
        let actual = context.map_or_else(|| "Unreported".into(), |n| format!("{n} tokens"));
        let mut line = |label: &str, planned: String, observed: String| {
            ui.horizontal_wrapped(|ui| {
                ui.label(bold(label, 14., WHITE));
                ui.label(small(planned));
                ui.label(mono(observed, WHITE));
            });
        };
        line("Context", format!("{} requested", self.context), actual);
        line(
            "Weights",
            plan.map_or_else(
                || "Unknown package".into(),
                |n| format!("{} package", gib(n)),
            ),
            self.sizes("model"),
        );
        line(
            "KV cache",
            cache.map_or_else(
                || "Estimate unavailable".into(),
                |v| format!("{:.2} MiB planned", v as f64 / MIB as f64),
            ),
            self.sizes("KV"),
        );
        if self.release == glimmer::ID {
            ui.label(small("The active Metal projections occupy about 14.10 GB. Rotated KV8 is allocated per request."));
            return;
        }
        if self.external.is_none() || self.buffers.iter().any(|b| b.kind == "RS") {
            let plan = if self.external.is_some() {
                "Server buffer".into()
            } else {
                format!("{:.2} MiB planned", RECURRENT as f64 / MIB as f64)
            };
            line("Recurrent", plan, self.sizes("RS"));
        }
        line(
            "Compute",
            format!("{} MiB allowance", WORKSPACE / MIB),
            self.sizes("compute"),
        );
        line("Output", "Server buffer".into(), self.sizes("output"));
        ui.label(small(
            "Server buffer sizes come from startup logs. CPU and Metal mappings may overlap.",
        ));
        if self.external.is_none() {
            ui.label(small("The plan includes the CPU n-gram table."));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_local_server_and_both_kv_banks_without_summing_mappings() {
        let mut load = Launch::new("12gb", 8192, Some(20 * GIB));
        for line in [
            "ggml_metal_device_init: GPU name:   MTL0 (Apple M5 Max)",
            "load_tensors: offloaded 41/41 layers to GPU",
            "load_tensors:   CPU_Mapped model buffer size =   272.81 MiB",
            "load_tensors:  MTL0_Mapped model buffer size =  8833.15 MiB",
            "llama_context: n_ctx                 = 8192",
            "llama_context:        CPU  output buffer size =     0.95 MiB",
            "llama_kv_cache:       MTL0 KV buffer size =    160.00 MiB",
            "llama_memory_recurrent:       MTL0 RS buffer size =    63.09 MiB",
            "llama_kv_cache:       MTL0 KV buffer size =    60.00 MiB",
            "sched_reserve:       MTL0 compute buffer size =   486.00 MiB",
            "sched_reserve:        CPU compute buffer size =     3.14 MiB",
            "sched_reserve:        CPU compute buffer size =     3.14 MiB",
            "~llama_context: CPU compute buffer size is 3.1377 MiB, matches expectation",
            "0.15.377.316 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 4096, kv_unified = 'false'",
        ] {
            load.observe(line);
        }
        assert_eq!(
            load.placement(),
            "Metal · Apple M5 Max · 41/41 layers on GPU"
        );
        assert_eq!(
            load.sizes("KV"),
            "220.00 MiB (160.00 MiB MTL0 + 60.00 MiB MTL0)"
        );
        assert_eq!(
            load.sizes("model"),
            "272.81 MiB CPU_Mapped · 8833.15 MiB MTL0_Mapped"
        );
        assert_eq!(load.sizes("RS"), "63.09 MiB MTL0");
        assert_eq!(load.sizes("output"), "0.95 MiB CPU");
        assert!(load.sizes("compute").starts_with("489.14 MiB"));
        assert_eq!(load.n_ctx, Some(8192));
        assert!(load.summary().contains("4096 tokens"));
    }

    #[test]
    fn detection_alone_is_not_placement_and_missing_metrics_are_not_zero() {
        let mut load = Launch::new("15gb", 2048, None);
        for line in [
            "ggml_metal_device_init: GPU name:   MTL0 (Apple M5 Max)",
            "ggml_metal_set_n_cb: n_cb = 4",
            "load_tensors: offloaded 44/41 layers to GPU",
            "llama_context: n_ctx_train = 1048576",
            "llama_kv_cache: MTL0 KV buffer size = NaN MiB",
            "llama_kv_cache: CPU KV buffer size = -100 MiB",
            "llama_kv_cache: CPU KV buffer size = 12 GB",
        ] {
            load.observe(line);
        }
        assert_eq!(load.placement(), "Placement unavailable");
        assert!(load.summary().contains("Context unreported"));
        assert_eq!(load.sizes("KV"), "Unreported");
        load.observe("load_tensors: CUDA_Host model buffer size = 128 MiB");
        load.observe("load_tensors: offloaded 0/41 layers to GPU");
        assert!(load.placement().starts_with("CPU"));
        load.observe("load_tensors: offloaded 12/41 layers to GPU");
        load.observe("load_tensors: offloaded 2/2 layers to GPU");
        load.observe("load_tensors: CUDA0 model buffer size = 128 MiB");
        assert_eq!(load.placement(), "CUDA · 12/41 layers on GPU");
        load.observe("llama_kv_cache: CPU KV buffer size = 0 MiB");
        assert_eq!(load.sizes("KV"), "0.00 MiB CPU");
    }

    fn sample(capacity: &Capacity, at: Instant, available: Option<u64>) {
        *capacity.inbox.lock().unwrap() = Some((
            at,
            Sample {
                available,
                ..Sample::default()
            },
        ));
    }

    #[test]
    fn snapshots_bracket_loading_and_stale_samples_cannot_cross_sessions() {
        let mut capacity = Capacity::default();
        sample(&capacity, Instant::now(), Some(23 * GIB));
        capacity.loading("12gb", 2048);
        assert_eq!(capacity.context(), 2048);
        capacity.server_log("load_tensors: offloaded 41/41 layers to GPU");
        capacity.ready();
        let ready = capacity.sample_after.unwrap();
        sample(&capacity, ready, Some(18 * GIB));
        capacity.receive();
        assert!(capacity.available().is_none());
        sample(&capacity, ready + Duration::from_millis(1), Some(14 * GIB));
        capacity.receive();
        capacity.ready();
        sample(&capacity, ready + Duration::from_millis(2), Some(11 * GIB));
        capacity.receive();
        let launch = capacity.launch.as_ref().unwrap();
        assert_eq!(launch.change(), "+9.00 GiB system use");
        assert_eq!(capacity.available(), Some(11 * GIB));
        let old = Instant::now();
        capacity.stopped();
        sample(&capacity, old, Some(11 * GIB));
        capacity.receive();
        assert!(capacity.available().is_none());
        capacity.server_log("load_tensors: offloaded 41/41 layers to GPU");
        capacity.ready();
        assert!(capacity.launch.is_none());
        capacity.loading("15gb", 4096);
        assert_eq!(capacity.launch.as_ref().unwrap().offload, None);
        assert_eq!(capacity.launch.as_ref().unwrap().before, None);
    }

    #[test]
    fn paused_stale_or_late_samples_cannot_invent_a_memory_change() {
        let mut capacity = Capacity::default();
        sample(&capacity, Instant::now() - PERIOD * 4, Some(18 * GIB));
        capacity.loading("12gb", 1024);
        assert!(capacity.launch.as_ref().unwrap().before.is_none());
        capacity.ready();
        capacity.sample_after = Some(Instant::now() - PERIOD * 4);
        sample(&capacity, Instant::now(), Some(GIB));
        capacity.receive();
        assert_eq!(capacity.available(), Some(GIB));
        assert!(capacity.launch.as_ref().unwrap().after.is_none());
        let mut load = Launch::new("12gb", 1024, Some(GIB));
        load.ready = true;
        load.after = Some(2 * GIB);
        assert_eq!(load.change(), "-1.00 GiB system use");
    }
}
