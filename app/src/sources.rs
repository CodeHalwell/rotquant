//! Local Transformers source inspection. Read metadata only, never load model code.
use crate::{
    engine::Run,
    style::{self, ERROR, MUTED, WHITE},
};
use eframe::egui::{self, Align, Color32, Label, Layout, Ui};
use serde_json::Value;
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    sync::mpsc,
    time::SystemTime,
};

const DENSE: &str = "local-dense.json";
const MB: u64 = 1 << 20;
const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";
const TOKENIZERS: [&str; 6] = [
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
];

// Additional files copied by rotquant.colab_bundle._model_files.
const SUPPORT: [&str; 9] = [
    "generation_config.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "merges.txt",
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
];

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.to_owned())
}

fn regular(path: &Path) -> io::Result<fs::File> {
    if !path.symlink_metadata()?.is_file() {
        return Err(invalid("Expected a regular file."));
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid("Expected a regular file."));
    }
    Ok(file)
}

// Hugging Face snapshots link to the same repository's content-addressed blobs.
// Do not use arbitrary links from a selected directory or a shard index.
fn source_file(dir: &Path, name: &str) -> io::Result<fs::File> {
    let path = dir.join(name);
    if !path.symlink_metadata()?.is_symlink() {
        return regular(&path);
    }
    let repo = dir
        .parent()
        .filter(|p| p.ends_with("snapshots"))
        .and_then(Path::parent)
        .filter(|p| {
            p.file_name()
                .is_some_and(|s| s.to_string_lossy().starts_with("models--"))
        })
        .ok_or_else(|| invalid("Choose a regular model folder or a Hugging Face snapshot."))?;
    let blob = path.canonicalize()?;
    if blob.parent() != Some(&repo.join("blobs"))
        || !blob
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return Err(invalid("Unrecognised snapshot link."));
    }
    regular(&blob)
}

fn json(mut file: fs::File, limit: u64) -> io::Result<Value> {
    if file.metadata()?.len() > limit {
        return Err(invalid("Metadata exceeds the inspection limit."));
    }
    let mut bytes = Vec::new();
    (&mut file).take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid("Metadata exceeds the inspection limit."));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn shard_index(index: fs::File) -> io::Result<(Value, BTreeSet<String>)> {
    let metadata = json(index, 16 * MB)?;
    let map = metadata
        .get("weight_map")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| invalid("The shard index needs a nonempty weight_map."))?;
    let mut names = BTreeSet::new();
    for name in map.values() {
        let name = name
            .as_str()
            .filter(|s| {
                s.ends_with(".safetensors")
                    && !s.starts_with('.')
                    && s.len() <= 255
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
            })
            .ok_or_else(|| invalid("Invalid safetensors shard filename."))?;
        names.insert(name.to_owned());
        if names.len() > 512 {
            return Err(invalid("More than 512 weight shards."));
        }
    }
    Ok((metadata, names))
}

struct IndexCache {
    folder: PathBuf,
    modified: Option<SystemTime>,
    bytes: u64,
    names: Result<BTreeSet<String>, String>,
}

thread_local! {
    // Keep only the current file list, never the per-tensor map or weight data.
    static INDEX_CACHE: RefCell<Option<IndexCache>> = const { RefCell::new(None) };
}

/// Preview checks the current shard files without reparsing the index on each
/// frame. Launch and assignment always read the index again before proceeding.
pub(crate) fn study_weights(path: &Path, upload: bool, refresh: bool) -> Result<(), String> {
    if upload {
        if path.is_symlink() {
            return Err("Choose a model folder without symbolic links for Colab.".into());
        }
        for name in ["config.json", SINGLE, INDEX]
            .into_iter()
            .chain(TOKENIZERS)
            .chain(SUPPORT)
        {
            if path.join(name).is_symlink() {
                return Err(format!(
                    "Colab cannot upload the symbolic link {name}. Use a Hub ID or a local copy."
                ));
            }
        }
    }
    let has = |name: &str| {
        path.join(name)
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() > 0)
    };
    if !has("config.json") {
        return Err("Choose a local Transformers folder containing config.json.".into());
    }
    let single = has(SINGLE);
    if !single && !has(INDEX) {
        return Err("Choose a model folder with safetensors weights or a shard index.".into());
    }
    if !TOKENIZERS.iter().any(|f| has(f)) {
        return Err("Choose a model folder that includes its tokenizer.".into());
    }
    if single {
        return Ok(());
    }
    let dir = path
        .canonicalize()
        .map_err(|_| "Cannot open the model folder.")?;
    let index = source_file(&dir, INDEX).map_err(|e| format!("Cannot read {INDEX}. {e}"))?;
    let info = index.metadata().map_err(|e| e.to_string())?;
    let modified = info.modified().ok();
    INDEX_CACHE.with_borrow_mut(|slot| {
        if refresh
            || modified.is_none()
            || slot.as_ref().is_none_or(|old| {
                old.folder != dir || old.modified != modified || old.bytes != info.len()
            })
        {
            *slot = Some(IndexCache {
                folder: dir.clone(),
                modified,
                bytes: info.len(),
                names: shard_index(index)
                    .map(|(_, names)| names)
                    .map_err(|e| format!("Check {INDEX}. {e}")),
            });
        }
        let names = slot
            .as_ref()
            .unwrap()
            .names
            .as_ref()
            .map_err(Clone::clone)?;
        for name in names {
            let shard = dir.join(name);
            let meta = shard
                .symlink_metadata()
                .map_err(|_| format!("Missing or unreadable shard · {name}"))?;
            if meta.is_symlink() && upload {
                return Err(format!(
                    "Colab cannot upload the linked shard {name}. Use a Hub ID or a local copy."
                ));
            }
            let meta = if meta.is_symlink() {
                source_file(&dir, name)
                    .and_then(|f| f.metadata())
                    .map_err(|_| format!("Missing or unrecognised snapshot shard · {name}"))?
            } else {
                meta
            };
            if !meta.is_file() || meta.len() == 0 {
                return Err(format!("Missing or empty shard · {name}"));
            }
        }
        Ok(())
    })
}

#[derive(Default)]
struct Weights {
    files: usize,
    bytes: u64,
    elements: u64,
    fused: bool,
}

fn weights(dir: &Path) -> io::Result<Weights> {
    let bad = || invalid("Invalid or incomplete safetensors checkpoint.");
    let mut names = BTreeSet::new();
    let mut mapping = None;
    if dir.join(SINGLE).symlink_metadata().is_ok() {
        names.insert(SINGLE.to_owned());
    } else if dir.join(INDEX).symlink_metadata().is_ok() {
        let (metadata, shards) = shard_index(source_file(dir, INDEX)?)?;
        names = shards;
        mapping = Some(metadata);
    } else {
        return Err(invalid("Missing model.safetensors or its shard index."));
    }
    let mut total = Weights::default();
    let mut budget = 64 * MB;
    let mut seen = 0;
    for name in names {
        let mut file = source_file(dir, &name)
            .map_err(|_| invalid(&format!("Missing or unreadable shard · {name}")))?;
        let size = file.metadata()?.len();
        let mut length = [0; 8];
        file.read_exact(&mut length).map_err(|_| bad())?;
        let n = u64::from_le_bytes(length);
        if n == 0 || n > budget || n + 8 >= size {
            return Err(bad());
        }
        budget -= n;
        let mut header = vec![0; n as usize];
        file.read_exact(&mut header)?;
        let tensors: Value = serde_json::from_slice(&header)?;
        let mut ranges = Vec::new();
        for (key, t) in tensors.as_object().ok_or_else(bad)? {
            if key == "__metadata__" {
                continue;
            }
            if mapping
                .as_ref()
                .is_some_and(|m| m["weight_map"][key] != name)
            {
                return Err(bad());
            }
            let shape = t["shape"].as_array().ok_or_else(bad)?;
            if shape.len() == 3
                && (key.contains("expert")
                    || key.ends_with("gate_up_proj")
                    || key.ends_with("down_proj"))
            {
                total.fused = true;
            }
            let count = shape
                .iter()
                .try_fold(1_u64, |v, d| v.checked_mul(d.as_u64()?))
                .ok_or_else(bad)?;
            let offsets = &t["data_offsets"];
            let start = offsets[0].as_u64().ok_or_else(bad)?;
            let end = offsets[1].as_u64().ok_or_else(bad)?;
            let width = match t["dtype"].as_str() {
                Some("F64" | "U64" | "I64") => 8,
                Some("F32" | "I32" | "U32") => 4,
                Some("F16" | "BF16" | "U16" | "I16") => 2,
                Some("I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0") => 1,
                _ => return Err(invalid("Unrecognised tensor storage type.")),
            };
            if count.checked_mul(width).and_then(|n| start.checked_add(n)) != Some(end) {
                return Err(bad());
            }
            ranges.push((start, end));
            total.elements = total.elements.checked_add(count).ok_or_else(bad)?;
            seen += 1;
        }
        ranges.sort_unstable();
        let mut cursor = 0;
        for (start, end) in ranges {
            if start != cursor {
                return Err(bad());
            }
            cursor = end;
        }
        if cursor != size - n - 8 {
            return Err(bad());
        }
        total.files += 1;
        total.bytes = total.bytes.checked_add(size).ok_or_else(bad)?;
    }
    if mapping.is_some_and(|m| m["weight_map"].as_object().unwrap().len() != seen) {
        return Err(bad());
    }
    Ok(total)
}

struct Profile {
    name: &'static str,
    reason: &'static str,
    candidate: bool,
}

// Mirror adapters.py plus the stricter auto_plan / auto_calibration entry gates.
// Config recognition can only suggest a study. Plan checks actual projection coverage.
fn profile(cfg: &Value, fused: bool) -> Profile {
    let family = cfg["model_type"].as_str().unwrap_or_default();
    let arch = cfg["architectures"][0].as_str().unwrap_or_default();
    let blocked = |name, reason| Profile {
        name,
        reason,
        candidate: false,
    };
    let candidate = |name, reason| Profile {
        name,
        reason,
        candidate: true,
    };
    match family {
        "inkling2_loop" => blocked(
            "Specialist",
            "Inkling uses a separate loop-aware expert experiment.",
        ),
        "qwen4_moe" | "qwen4_exp" => blocked(
            "Specialist",
            "Use the Qwen4 workflow or the pinned Clef decision experiment.",
        ),
        "nemotron_h" | "nemotron_h_omni" | "nemotron_h_puzzle" => blocked(
            "Needs adapter",
            "Use Agents → Prepare a recipe to review the recurrent and expert layout.",
        ),
        "gemma4"
        | "gemma4_text"
        | "gemma4_unified"
        | "gemma4_unified_text"
        | "muse_glimmer"
        | "muse_glimmer_text" => {
            let text = if cfg["text_config"].is_object() {
                &cfg["text_config"]
            } else {
                cfg
            };
            if fused
                || text["enable_moe_block"] == true
                || text["num_experts"].as_u64().unwrap_or(0) > 0
            {
                blocked(
                    "Needs adapter",
                    "The fused experts need a dedicated adapter. Review the plan in Agents.",
                )
            } else {
                blocked(
                    "Metadata only",
                    "Open Agents → Prepare a recipe for estimates. Full compression is unverified.",
                )
            }
        }
        _ if cfg["is_encoder_decoder"] == true
            || matches!(
                family,
                "bart" | "mbart" | "mt5" | "t5" | "bert" | "deberta" | "deberta-v2" | "roberta"
            ) =>
        {
            blocked("Encoder", "A compression study requires a causal decoder.")
        }
        _ if !cfg["quantization_config"].is_null()
            || !cfg["text_config"]["quantization_config"].is_null() =>
        {
            blocked(
                "Pre-quantised",
                "Choose the original floating-point checkpoint.",
            )
        }
        _ if fused => blocked(
            "Fused experts",
            "The general optimiser cannot replace fused expert projections.",
        ),
        _ if arch.contains("Classification")
            || arch.contains("ForMaskedLM")
            || arch.contains("ForQuestionAnswering") =>
        {
            blocked(
                "Task model",
                "Choose a checkpoint with a causal language head.",
            )
        }
        "gemma" | "gemma2" | "gemma3_text" | "llama" | "mistral" | "phi" | "phi3" | "qwen2"
        | "qwen3" => candidate(
            "Dense decoder",
            "Inspect the plan to check projection coverage and memory.",
        ),
        "deepseek_v2" | "deepseek_v3" | "mixtral" | "qwen2_moe" | "qwen3_moe" | "qwen3_5_moe" => {
            candidate(
                "Mixture of experts",
                "Check the plan for fused experts before compression.",
            )
        }
        "qwen3_5" | "qwen3_5_text" => candidate(
            "Hybrid decoder",
            "The general recipe targets text projections.",
        ),
        "gemma3" | "llava" | "qwen2_5_vl" | "qwen2_vl" | "qwen3_vl" => candidate(
            "Multimodal",
            "Text projections only. The source processor is also required.",
        ),
        _ if arch.ends_with("ForCausalLM") && cfg["auto_map"].is_null() && family != "gpt2" => {
            candidate(
                "Generic decoder",
                "Unverified family. Inspect the plan for supported linear projections.",
            )
        }
        _ => blocked(
            "Unverified",
            "No recognised causal decoder profile. Custom model code stays disabled.",
        ),
    }
}

struct Source {
    path: PathBuf,
    profile: Profile,
    info: String,
    storage: String,
    missing: Option<String>,
}

fn inspect(path: &Path) -> io::Result<Source> {
    let path = path.canonicalize()?;
    let cfg = json(
        source_file(&path, "config.json")
            .map_err(|_| invalid("Choose a Transformers folder containing config.json."))?,
        MB,
    )?;
    let family = cfg["model_type"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() < 128 && !s.chars().any(char::is_control))
        .ok_or_else(|| invalid("Missing model_type in config.json."))?;
    let text = [&cfg["text_config"], &cfg["llm_config"]]
        .into_iter()
        .find(|v| v.is_object())
        .unwrap_or(&cfg);
    let mut fields = vec![family.to_string()];
    for (key, label) in [
        ("num_hidden_layers", "layers"),
        ("hidden_size", "width"),
        ("num_experts", "experts"),
        ("max_position_embeddings", "context"),
    ] {
        let value = match key {
            "num_hidden_layers" => text[key]
                .as_u64()
                .or_else(|| text["block_configs"].as_array().map(|a| a.len() as u64)),
            "num_experts" if text["block_configs"].is_array() => None,
            "num_experts" => text[key]
                .as_u64()
                .or_else(|| text["n_routed_experts"].as_u64()),
            "max_position_embeddings" => text[key]
                .as_u64()
                .or_else(|| text["model_max_length"].as_u64())
                .or_else(|| cfg["model_max_length"].as_u64()),
            _ => text[key].as_u64(),
        };
        if let Some(v) = value {
            fields.push(format!("{v} {label}"));
        }
    }
    let inventory = weights(&path);
    let profile = profile(&cfg, inventory.as_ref().is_ok_and(|w| w.fused));
    let (storage, missing) = match inventory {
        Err(e) => (String::new(), Some(e.to_string())),
        Ok(w) => {
            let tokenizer = TOKENIZERS.iter().any(|name| {
                source_file(&path, name)
                    .and_then(|f| f.metadata())
                    .is_ok_and(|m| m.len() > 0)
            });
            let stored = if w.elements >= 1_000_000_000 {
                format!("{:.2}B", w.elements as f64 / 1e9)
            } else if w.elements >= 1_000_000 {
                format!("{:.1}M", w.elements as f64 / 1e6)
            } else {
                w.elements.to_string()
            };
            let size = if w.bytes >= 1_000_000_000 {
                format!("{:.3} GB", w.bytes as f64 / 1e9)
            } else {
                format!("{:.2} MB", w.bytes as f64 / 1e6)
            };
            (
                format!(
                    "{stored} stored elements   ·   {size}   ·   {} safetensors file{}",
                    w.files,
                    if w.files == 1 { "" } else { "s" }
                ),
                (!tokenizer).then(|| "A local tokenizer is required.".into()),
            )
        }
    };
    Ok(Source {
        path,
        profile,
        info: fields.join("   ·   "),
        storage,
        missing,
    })
}

struct Recipe {
    file: String,
    title: String,
    summary: String,
    kind: &'static str,
    launchable: bool,
    tiers: Vec<String>,
}

impl Recipe {
    fn parse(file: &str, spec: &Value) -> Option<Self> {
        let model = spec["model"].as_str()?;
        let mut tiers = vec![];
        if let Some(bits) = spec["settings"]["bits"].as_array() {
            for n in bits
                .iter()
                .filter_map(Value::as_u64)
                .filter(|n| matches!(n, 1..=6 | 8))
            {
                let name = format!("RQ{n}");
                if !tiers.contains(&name) {
                    tiers.push(name);
                }
            }
        }
        let (title, summary, kind, launchable) = match spec["format"].as_str()? {
            "rotquant-special-v1" => (
                model,
                match model {
                    "Cloudflare/clef-2" => "W4 experts with the original decision head",
                    "thinkingmachines/Inkling-2-Mini" => {
                        "W3 experts with W4 in the repeated layers"
                    }
                    "thinkingmachines/Inkling-2-Mini-Base" => {
                        "Index inspection only · raw completions"
                    }
                    _ => "Separate experimental workflow",
                }
                .to_owned(),
                "Research only",
                false,
            ),
            "rotquant-recipe-v1" if spec["smoke"] == true => (
                "CPU smoke test",
                "Synthetic data for checking a local setup".into(),
                "Diagnostics",
                false,
            ),
            "rotquant-recipe-v1" if file == DENSE => (
                "Local decoder",
                "Llama, Mistral, Gemma, Phi and Qwen text models".into(),
                "General",
                true,
            ),
            "rotquant-recipe-v1"
                if spec["plan_only"] != true
                    && spec["regression_only"] != true
                    && spec["revision"].as_str().is_some_and(|s| {
                        s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
                    }) =>
            {
                (
                    model,
                    format!("Pinned Hub source   ·   {}", tiers.join("   ")),
                    if spec["settings"]["joint"] == true {
                        "Joint"
                    } else {
                        "General"
                    },
                    true,
                )
            }
            _ => return None,
        };
        Some(Self {
            file: file.into(),
            title: title.into(),
            summary,
            kind,
            launchable,
            tiers,
        })
    }

    fn draft(&self, source: Option<&Source>) -> Option<Run> {
        if !self.launchable {
            return None;
        }
        let model = if self.file == DENSE {
            let source = source?;
            if !source.profile.candidate || source.missing.is_some() {
                return None;
            }
            source.path.to_str()?.to_owned()
        } else {
            String::new()
        };
        Some(Run {
            recipe: format!("recipes/{}", self.file),
            model,
            tiers: if self.tiers.is_empty() {
                vec!["RQ3".into(), "RQ4".into(), "RQ5".into()]
            } else {
                self.tiers.clone()
            },
            rounds: 3,
            offline: self.file == DENSE,
            ..Default::default()
        })
    }
}

fn catalogue(root: &Path) -> io::Result<Vec<Recipe>> {
    let folder = root.join("recipes");
    if !folder.symlink_metadata()?.is_dir() {
        return Err(invalid("Missing recipe folder."));
    }
    let mut items = Vec::new();
    for entry in fs::read_dir(folder)?.take(128) {
        let entry = entry?;
        let name = entry.file_name();
        let Some(file) = name
            .to_str()
            .filter(|s| s.ends_with(".json") && !s.starts_with('.'))
        else {
            continue;
        };
        if let Ok(spec) = regular(&entry.path()).and_then(|file| json(file, MB))
            && let Some(recipe) = Recipe::parse(file, &spec)
        {
            items.push(recipe);
        }
    }
    items.sort_by_key(|v| (v.file != DENSE, !v.launchable, v.file.clone()));
    Ok(items)
}

#[derive(Default)]
pub struct Sources {
    pub requested_plan: Option<usize>,
    pub requested_url: bool,
    root: PathBuf,
    recipes: Vec<Recipe>,
    picked: Option<io::Result<Source>>,
    pending: Option<mpsc::Receiver<io::Result<Source>>>,
    query: String,
    error: Option<String>,
}

impl Sources {
    pub fn show(
        &mut self,
        ui: &mut Ui,
        root: &Path,
        accent: Color32,
        can_plan: bool,
    ) -> Option<Run> {
        let mut draft = None;
        ui.horizontal_wrapped(|ui| {
            ui.label(style::bold("Transformers checkpoint", 18., WHITE));
            if ui
                .add_enabled(self.pending.is_none(), egui::Button::new("Choose folder"))
                .clicked()
                && let Some(dir) = rfd::FileDialog::new()
                    .set_title("Select the folder containing config.json")
                    .pick_folder()
            {
                let (tx, rx) = mpsc::channel();
                self.pending = Some(rx);
                self.picked = None;
                let ctx = ui.ctx().clone();
                std::thread::spawn(move || {
                    let _ = tx.send(inspect(&dir));
                    ctx.request_repaint();
                });
            }
        });
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(result) => {
                    self.picked = Some(result);
                    self.pending = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending = None;
                    self.picked = Some(Err(invalid("Inspection stopped.")));
                }
                Err(mpsc::TryRecvError::Empty) => {
                    ui.spinner();
                }
            }
        }
        if self.root != root {
            self.root = root.into();
            self.error = None;
            self.recipes = catalogue(root).unwrap_or_else(|e| {
                self.error = Some(e.to_string());
                vec![]
            });
        }
        match &self.picked {
            Some(Ok(source)) => style::card(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(style::bold(
                        source
                            .path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy(),
                        17.,
                        WHITE,
                    ));
                    ui.label(style::bold(source.profile.name, 14., accent));
                });
                ui.label(style::small(&source.info));
                if !source.storage.is_empty() {
                    ui.label(&source.storage).on_hover_text("Tensor shapes count stored elements, including buffers. Shared and packed weights can differ from parameter counts.");
                }
                ui.label(style::small(source.profile.reason));
                if let Some(problem) = &source.missing {
                    ui.colored_label(ERROR, problem);
                }
                ui.add(
                    Label::new(style::mono(source.path.display().to_string(), MUTED)).truncate(),
                )
                .on_hover_text(source.path.display().to_string());
                if let Some(run) = self
                    .recipes
                    .iter()
                    .find(|r| r.file == DENSE)
                    .and_then(|r| r.draft(Some(source)))
                    && ui.add(style::action("Open in Optimise", accent)).clicked()
                {
                    draft = Some(run);
                }
            }),
            Some(Err(e)) => {
                ui.colored_label(ERROR, e.to_string());
            }
            None => {
                ui.label(style::small("Choose a folder with config.json, a tokenizer and safetensors. Inspection reads headers only."));
            }
        }
        ui.add_space(10.);
        ui.horizontal_wrapped(|ui| {
            ui.label(style::bold("Model plans", 18., WHITE));
            if ui
                .add_enabled(can_plan, egui::Button::new("Plan from URL"))
                .clicked()
            {
                self.requested_url = true;
            }
            ui.add(
                egui::TextEdit::singleline(&mut self.query)
                    .desired_width(190.)
                    .hint_text("Search models or recipes"),
            );
            if ui.small_button("Refresh").clicked() {
                self.root.clear();
            }
        });
        ui.label(style::small(
            "Prepare a recipe in Agents. Planning works offline without model weights.",
        ));
        let needle = self.query.trim().to_lowercase();
        let mut count = 0;
        for (index, target) in crate::recipe_agent::targets().iter().enumerate() {
            if !target.matches(&needle) {
                continue;
            }
            count += 1;
            ui.horizontal(|ui| {
                style::row_title(ui, &target.title, 15., 265.).on_hover_text(target.model());
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .add_enabled(can_plan, egui::Button::new("Prepare recipe"))
                        .on_disabled_hover_text("Finish the active agent task first.")
                        .clicked()
                    {
                        self.requested_plan = Some(index);
                    }
                    ui.label(style::small(target.stage.label()));
                });
            });
        }
        if let Some(msg) = &self.error {
            ui.colored_label(ERROR, msg);
        }
        let mut first = true;
        for recipe in &self.recipes {
            if recipe.file == "inkling-2-mini-base.json" {
                continue;
            }
            if ![&*recipe.title, &*recipe.summary, &*recipe.file, recipe.kind]
                .iter()
                .any(|s| s.to_lowercase().contains(&needle))
            {
                continue;
            }
            if first {
                ui.add_space(12.);
                ui.label(style::bold("Study and research recipes", 18., WHITE));
                ui.label(style::small("Local folders stay offline. Hub recipes allow downloads when you inspect or start a study."));
                first = false;
            }
            count += 1;
            ui.separator();
            ui.horizontal(|ui| {
                style::row_title(ui, &recipe.title, 16., 170.).on_hover_text(&recipe.title);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if let Some(run) = recipe.draft(None) {
                        if ui.button("Open in Optimise").clicked() {
                            draft = Some(run);
                        }
                    } else {
                        ui.label(style::bold(
                            recipe.kind,
                            14.,
                            if recipe.launchable { accent } else { MUTED },
                        ));
                    }
                });
            });
            ui.label(style::small(&recipe.summary));
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    Label::new(style::mono(format!("recipes/{}", recipe.file), MUTED))
                        .selectable(true),
                );
                if ui.small_button("Copy path").clicked() {
                    ui.ctx().copy_text(
                        root.join("recipes")
                            .join(&recipe.file)
                            .display()
                            .to_string(),
                    );
                }
            });
        }
        if count == 0 && self.error.is_none() {
            ui.label(style::small("No matching compression recipes."));
        }
        draft
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir()
                .canonicalize()
                .unwrap()
                .join(format!("rq-source-{}-{stamp}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            fs::write(
                dir.join("config.json"),
                r#"{"model_type":"llama","num_hidden_layers":2,"hidden_size":256}"#,
            )
            .unwrap();
            fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
            Self(dir)
        }
        fn shard(&self, name: &str, key: &str, shape: &[u64]) {
            let header =
                json!({key:{"dtype":"F16","shape":shape,"data_offsets":[0,16]}}).to_string();
            let bytes = [
                &(header.len() as u64).to_le_bytes()[..],
                header.as_bytes(),
                &[0_u8; 16],
            ]
            .concat();
            fs::write(self.0.join(name), bytes).unwrap();
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn local_draft_is_offline_and_needs_complete_weights() {
        let dir = Temp::new();
        let recipes = catalogue(&crate::root()).unwrap();
        let local = recipes.iter().find(|r| r.file == DENSE).unwrap();
        assert!(local.draft(Some(&inspect(&dir.0).unwrap())).is_none());
        dir.shard("model.safetensors", "proj.weight", &[2, 4]);
        let source = inspect(&dir.0).unwrap();
        assert!(source.storage.contains("8 stored elements") && source.info.contains("2 layers"));
        let run = local.draft(Some(&source)).unwrap();
        assert_eq!(Path::new(&run.model), dir.0);
        assert!(run.offline && !run.confirm && !run.colab.enabled && run.holdout_data.is_empty());
        assert_eq!(run.recipe, "recipes/local-dense.json");
        fs::remove_file(dir.0.join("tokenizer.json")).unwrap();
        assert!(local.draft(Some(&inspect(&dir.0).unwrap())).is_none());
    }

    #[test]
    fn index_and_shards_must_agree_and_stay_in_folder() {
        let dir = Temp::new();
        let index = dir.0.join("model.safetensors.index.json");
        fs::write(
            &index,
            r#"{"weight_map":{"a":"1.safetensors","b":"2.safetensors"}}"#,
        )
        .unwrap();
        dir.shard("1.safetensors", "a", &[8]);
        assert!(weights(&dir.0).is_err());
        assert!(
            study_weights(&dir.0, false, false)
                .unwrap_err()
                .contains("2.safetensors")
        );
        dir.shard("2.safetensors", "b", &[4, 2]);
        assert_eq!(weights(&dir.0).unwrap().elements, 16);
        // The cached name list must still check whether each file is present.
        study_weights(&dir.0, false, false).unwrap();
        study_weights(&dir.0, true, true).unwrap();
        fs::remove_file(dir.0.join("2.safetensors")).unwrap();
        assert!(
            study_weights(&dir.0, true, false)
                .unwrap_err()
                .contains("2.safetensors")
        );
        dir.shard("2.safetensors", "b", &[4, 3]);
        assert!(weights(&dir.0).is_err());
        dir.shard("2.safetensors", "other", &[8]);
        assert!(weights(&dir.0).is_err());
        fs::write(index, r#"{"weight_map":{"a":"../1.safetensors"}}"#).unwrap();
        assert!(weights(&dir.0).is_err());
        assert!(
            study_weights(&dir.0, false, true)
                .unwrap_err()
                .contains("filename")
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_files_are_not_uploadable_even_if_they_are_valid_cached_weights() {
        use std::os::unix::fs::symlink;
        let dir = Temp::new();
        let repo = dir.0.join("models--owner--repo");
        let snapshot = repo.join("snapshots").join("a".repeat(40));
        let blob = repo.join("blobs").join("b".repeat(64));
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        for name in ["config.json", "tokenizer.json"] {
            fs::copy(dir.0.join(name), snapshot.join(name)).unwrap();
        }
        fs::write(
            snapshot.join(INDEX),
            r#"{"weight_map":{"a":"1.safetensors"}}"#,
        )
        .unwrap();
        dir.shard("1.safetensors", "a", &[8]);
        fs::rename(dir.0.join("1.safetensors"), &blob).unwrap();
        symlink(&blob, snapshot.join("1.safetensors")).unwrap();
        study_weights(&snapshot, false, true).unwrap();
        assert_eq!(weights(&snapshot).unwrap().files, 1);
        assert!(
            study_weights(&snapshot, true, false)
                .unwrap_err()
                .contains("1.safetensors")
        );
        let index = repo.join("blobs").join("c".repeat(40));
        fs::rename(snapshot.join(INDEX), &index).unwrap();
        symlink(&index, snapshot.join(INDEX)).unwrap();
        study_weights(&snapshot, false, true).unwrap();
        assert!(
            study_weights(&snapshot, true, true)
                .unwrap_err()
                .contains(INDEX)
        );
        fs::remove_file(&blob).unwrap();
        assert!(study_weights(&snapshot, false, false).is_err());

        dir.shard(SINGLE, "a", &[8]);
        symlink(dir.0.join("config.json"), dir.0.join("merges.txt")).unwrap();
        study_weights(&dir.0, false, true).unwrap();
        assert!(
            study_weights(&dir.0, true, true)
                .unwrap_err()
                .contains("merges.txt")
        );
    }

    #[test]
    fn separate_profiles_and_protected_models() {
        for family in ["llama", "phi3", "mistral", "gemma2"] {
            assert!(profile(&json!({"model_type":family}), false).candidate);
        }
        for family in ["bert", "bart", "qwen4_moe", "inkling2_loop", "mystery"] {
            assert!(!profile(&json!({"model_type":family}), false).candidate);
        }
        assert!(
            !profile(
                &json!({"model_type":"llama","quantization_config":{"bits":4}}),
                false
            )
            .candidate
        );
        let dir = Temp::new();
        dir.shard("model.safetensors", "mlp.experts.down_proj", &[2, 2, 2]);
        assert!(!inspect(&dir.0).unwrap().profile.candidate);
        let recipes = catalogue(&crate::root()).unwrap();
        for name in ["inkling-2-mini.json", "clef-2.json", "local-smoke.json"] {
            assert!(
                recipes
                    .iter()
                    .find(|r| r.file == name)
                    .unwrap()
                    .draft(None)
                    .is_none()
            );
        }
        assert!(!recipes.iter().any(|r| r.file.contains("fidelity")));
    }

    #[cfg(unix)]
    #[test]
    fn only_repo_local_snapshot_links_are_allowed() {
        let dir = Temp::new();
        let repo = dir.0.join("models--owner--repo");
        let snapshot = repo.join("snapshots").join("a".repeat(40));
        let blob = repo.join("blobs").join("b".repeat(64));
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, b"{}").unwrap();
        std::os::unix::fs::symlink(&blob, snapshot.join("config.json")).unwrap();
        assert!(source_file(&snapshot, "config.json").is_ok());
        std::os::unix::fs::symlink(dir.0.join("config.json"), snapshot.join("other.json")).unwrap();
        assert!(source_file(&snapshot, "other.json").is_err());
    }
}
