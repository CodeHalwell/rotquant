//! Machine-local model paths. Loading settings never starts a model.
use crate::style::{self, ERROR, WHITE};
use eframe::egui;
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{
    env, fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

const MAX_JSON: u64 = 64 * 1024;
const SERVER_REQUIRED: &str = "Choose a patched llama-server in System for local checkpoints.";

#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Paths {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    glimmer: String,
    model_12gb: String,
    model_15gb: String,
    llama_server: String,
}

fn config_file() -> Option<PathBuf> {
    let home = PathBuf::from(env::var_os("HOME")?);
    #[cfg(target_os = "macos")]
    let parent = home.join("Library/Application Support");
    #[cfg(not(target_os = "macos"))]
    let parent = env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .unwrap_or_else(|| home.join(".config"));
    parent
        .is_absolute()
        .then(|| parent.join("RotQuant/Studio/machine.json"))
}

// Never follow a symlink to a settings file or manifest. Bound reads even if a
// file grows between the size check and the read.
fn read_json<T: serde::de::DeserializeOwned>(file: &Path) -> io::Result<T> {
    let meta = file.symlink_metadata()?;
    if !meta.is_file() || meta.len() > MAX_JSON {
        return Err(io::Error::other("Expected a small, regular JSON file"));
    }
    let mut open = fs::OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let mut bytes = Vec::new();
    open.open(file)?
        .take(MAX_JSON + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_JSON {
        return Err(io::Error::other("JSON file too large"));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn resolve(root: &Path, value: &str, label: &str) -> Result<PathBuf, String> {
    if value.chars().any(char::is_control) {
        return Err(format!("{label} contains a control character."));
    }
    let path = if let Some(relative) = value.strip_prefix("~/") {
        PathBuf::from(env::var_os("HOME").ok_or("No home directory available.")?).join(relative)
    } else {
        root.join(value)
    };
    let error = |e| format!("Cannot access {label} ({e}).");
    if path.symlink_metadata().map_err(error)?.is_symlink() {
        return Err(format!("Choose the original {label} instead of a link."));
    }
    path.canonicalize().map_err(error)
}

impl Paths {
    fn environment() -> Self {
        let get = |key| {
            env::var_os(key)
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        Self {
            glimmer: get("ROTQUANT_GLIMMER_MODEL"),
            model_12gb: get("ROTQUANT_12GB_MODEL"),
            model_15gb: get("ROTQUANT_15GB_MODEL"),
            llama_server: get("ROTQUANT_LLAMA_SERVER"),
        }
    }

    fn model(&self, release: &str) -> Result<&str, String> {
        match release {
            "12gb" => Ok(&self.model_12gb),
            "15gb" => Ok(&self.model_15gb),
            _ => Err("Choose a published release.".into()),
        }
    }

    fn checkpoint(&self, root: &Path, release: &str) -> Result<Option<PathBuf>, String> {
        let value = self.model(release)?;
        if value.is_empty() {
            return Ok(None);
        }
        let label = if release == "12gb" { "12 GB" } else { "15 GB" };
        let folder = resolve(root, value, &format!("{label} checkpoint"))?;
        let expected = if release == "12gb" {
            "rotquant-qwen4-twelve-v1"
        } else {
            "rotquant-qwen4-hybrid-v1"
        };
        // These are lightweight layout checks. The serving process still
        // checks the pinned manifest digest and every file before executing.
        if !folder.is_dir()
            || !folder
                .join("backbone.gguf")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file())
            || !folder
                .join("ngram")
                .symlink_metadata()
                .is_ok_and(|m| m.is_dir())
            || !folder
                .join("ngram/manifest.json")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file())
            || !read_json::<serde_json::Value>(&folder.join("manifest.json"))
                .is_ok_and(|value| value["format"] == expected)
        {
            return Err(format!(
                "Choose the {label} model folder containing manifest.json, backbone.gguf and ngram."
            ));
        }
        Ok(Some(folder))
    }

    fn server(&self, root: &Path) -> Result<PathBuf, String> {
        if self.llama_server.is_empty() {
            return Err(SERVER_REQUIRED.into());
        }
        let path = resolve(root, &self.llama_server, "llama-server")?;
        if !path.is_file() || path.file_name().is_none_or(|n| n != "llama-server") {
            return Err("Choose the patched llama-server executable.".into());
        }
        #[cfg(unix)]
        if !path
            .metadata()
            .is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
        {
            return Err("The selected llama-server is not executable.".into());
        }
        Ok(path)
    }

    fn glimmer_folder(&self, root: &Path) -> Result<Option<PathBuf>, String> {
        if self.glimmer.trim().is_empty() {
            return Ok(None);
        }
        let folder = resolve(root, &self.glimmer, "Glimmer model folder")?;
        let info: serde_json::Value = read_json(&folder.join("model.json"))
            .map_err(|_| "Choose the Glimmer folder containing model.json and model.rqmx.")?;
        if info["format"] != "RQGLM3D"
            || info["bytes"].as_u64() != Some(crate::glimmer::PACKAGE)
            || !folder
                .join("model.rqmx")
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == crate::glimmer::PACKAGE)
        {
            return Err("Choose the original 11 GB Glimmer RQGLM3D model folder.".into());
        }
        Ok(Some(folder))
    }

    fn checked(&self, root: &Path) -> Result<Self, String> {
        let small = self.checkpoint(root, "12gb")?;
        let large = self.checkpoint(root, "15gb")?;
        let server = if small.is_some() || large.is_some() || !self.llama_server.is_empty() {
            Some(self.server(root)?)
        } else {
            None
        };
        let text = |path: Option<PathBuf>| {
            path.unwrap_or_default()
                .into_os_string()
                .into_string()
                .map_err(|_| "Choose a UTF-8 path.".to_string())
        };
        Ok(Self {
            glimmer: text(self.glimmer_folder(root)?)?,
            model_12gb: text(small)?,
            model_15gb: text(large)?,
            llama_server: text(server)?,
        })
    }

    fn write(&self, path: &Path) -> io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        if bytes.len() as u64 > MAX_JSON {
            return Err(io::Error::other("Paths exceed the settings size limit"));
        }
        fs::create_dir_all(path.parent().unwrap())?;
        let temp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&temp)?;
        let result = file
            .write_all(&bytes)
            .and_then(|_| file.sync_all())
            .and_then(|_| fs::rename(&temp, path));
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
}

pub(super) struct Settings {
    file: Option<PathBuf>,
    active: Paths,
    draft: Paths,
    load_error: Option<String>,
    result: Option<Result<(), String>>,
}

impl Settings {
    pub(super) fn load() -> Self {
        Self::from_file(config_file(), Paths::environment())
    }

    fn from_file(file: Option<PathBuf>, defaults: Paths) -> Self {
        let (active, load_error) = match file.as_deref().map(read_json::<Paths>) {
            Some(Ok(saved)) => (saved, None),
            Some(Err(e)) if e.kind() != io::ErrorKind::NotFound => (
                defaults,
                Some(format!(
                    "Cannot read saved machine paths ({e}). Review and save paths in System."
                )),
            ),
            _ => (defaults, None),
        };
        Self {
            file,
            draft: active.clone(),
            active,
            load_error,
            result: None,
        }
    }

    fn save(&mut self, root: &Path) -> Result<(), String> {
        let file = self
            .file
            .as_deref()
            .ok_or("No user settings directory is available.")?;
        let paths = self.draft.checked(root)?;
        paths
            .write(file)
            .map_err(|e| format!("Could not save machine paths ({e})."))?;
        self.draft = paths.clone();
        self.active = paths;
        self.load_error = None;
        Ok(())
    }

    pub(super) fn launch_hint(&self, release: &str) -> &'static str {
        if self.load_error.is_some() || self.draft != self.active {
            "Review local paths in System before starting."
        } else if release == crate::glimmer::ID {
            if self.active.glimmer.trim().is_empty() {
                "First load downloads 11 GB from Hugging Face and prepares the Metal runtime."
            } else {
                "Uses your local checkpoint and prepares the Metal runtime."
            }
        } else if self
            .active
            .model(release)
            .is_ok_and(|value| !value.is_empty())
        {
            "Uses your local checkpoint and patched llama-server after verification."
        } else {
            "First start may download the checkpoint and build llama.cpp."
        }
    }

    pub(super) fn glimmer_folder(&self, root: &Path) -> Result<Option<PathBuf>, String> {
        if let Some(error) = &self.load_error {
            return Err(error.clone());
        }
        if self.active.glimmer != self.draft.glimmer {
            return Err("Save or discard the Glimmer path change in System first.".into());
        }
        self.active.glimmer_folder(root)
    }

    pub(super) fn generic_server(&self, root: &Path) -> Result<PathBuf, String> {
        if let Some(error) = &self.load_error {
            return Err(error.clone());
        }
        if self.active != self.draft {
            return Err("Save or discard your local path changes in System first.".into());
        }
        if self.active.llama_server.is_empty() {
            return Paths {
                llama_server: "third_party/llama.cpp/build-rotquant/bin/llama-server".into(),
                ..Default::default()
            }
            .server(root)
            .map_err(|_| "Select a local llama-server executable in System.".into());
        }
        self.active.server(root)
    }

    pub(super) fn selected(
        &self,
        root: &Path,
        release: &str,
    ) -> Result<(Option<PathBuf>, Option<PathBuf>), String> {
        if let Some(error) = &self.load_error {
            return Err(error.clone());
        }
        if self.active != self.draft {
            return Err(
                "Save or discard your local path changes in System before starting.".into(),
            );
        }
        match self.active.checkpoint(root, release)? {
            Some(folder) => Ok((Some(folder), Some(self.active.server(root)?))),
            None => Ok((None, None)),
        }
    }

    pub(super) fn show(&mut self, ui: &mut egui::Ui, root: &Path) {
        style::card(ui, |ui| {
            ui.label(style::bold("Local models", 18., WHITE));
            let before = self.draft.clone();
            style::field(
                ui,
                "Glimmer 11 GB",
                &mut self.draft.glimmer,
                "Automatic download from Hugging Face",
                true,
            );
            ui.label(style::small("Leave blank to download Glimmer once and reuse the cached files. To use your own copy, choose the folder with model.json and model.rqmx."));
            ui.separator();
            ui.label(style::bold("Qwen4 files", 16., WHITE));
            ui.label(style::small("Choose a model folder and a trusted, patched llama-server. A blank model path uses the standard launcher on Start server."));
            style::field(
                ui,
                "12 GB model",
                &mut self.draft.model_12gb,
                "Optional model folder",
                true,
            );
            style::field(
                ui,
                "15 GB model",
                &mut self.draft.model_15gb,
                "Optional model folder",
                true,
            );
            style::field(
                ui,
                "llama-server",
                &mut self.draft.llama_server,
                "Path to executable",
                false,
            );
            if before != self.draft {
                self.result = None;
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("Save paths").clicked() {
                    self.result = Some(self.save(root));
                }
                if ui.button("Use environment").clicked() {
                    self.draft = Paths::environment();
                    self.result = None;
                }
                if self.draft != self.active && ui.button("Discard").clicked() {
                    self.draft = self.active.clone();
                    self.result = None;
                }
            });
            if let Some(Err(e)) = &self.result {
                ui.colored_label(ERROR, e);
            } else if let Some(e) = &self.load_error {
                ui.colored_label(ERROR, e);
            } else if self.draft != self.active {
                ui.label(style::small(
                    "Unsaved changes. Save paths to use them on the next start.",
                ));
            } else if self.result.is_some() {
                ui.label(style::small("Saved for the next server start."));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Endpoint, server_command};

    #[test]
    fn glimmer_is_optional_for_existing_settings_and_validates_explicit_paths() {
        let mut paths: Paths =
            serde_json::from_str(r#"{"model_12gb":"","model_15gb":"","llama_server":""}"#).unwrap();
        let fixture = Fixture::new();
        assert_eq!(paths.glimmer_folder(&fixture.0).unwrap(), None);
        assert!(
            Settings::from_file(None, paths.clone())
                .launch_hint(crate::glimmer::ID)
                .contains("Hugging Face")
        );
        paths.glimmer = fixture.0.to_str().unwrap().to_owned();
        assert!(
            Settings::from_file(None, paths.clone())
                .launch_hint(crate::glimmer::ID)
                .contains("local checkpoint")
        );
        assert!(paths.glimmer_folder(&fixture.0).is_err());
    }

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let folder = env::temp_dir().canonicalize().unwrap().join(format!(
                "rq-machine-{}-{:?}-{}",
                std::process::id(),
                std::thread::current().id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&folder).unwrap();
            Self(folder)
        }
        fn config(&self) -> PathBuf {
            self.0.join("machine.json")
        }
        fn paths(&self) -> Paths {
            let small = "12 GB $x;echo";
            let large = "15 GB local";
            for (folder, kind) in [
                (small, "rotquant-qwen4-twelve-v1"),
                (large, "rotquant-qwen4-hybrid-v1"),
            ] {
                let folder = self.0.join(folder);
                fs::create_dir_all(folder.join("ngram")).unwrap();
                fs::write(
                    folder.join("manifest.json"),
                    serde_json::json!({"format":kind}).to_string(),
                )
                .unwrap();
                fs::write(folder.join("backbone.gguf"), []).unwrap();
                fs::write(folder.join("ngram/manifest.json"), "{}").unwrap();
            }
            let server = self.0.join("llama-server");
            fs::write(&server, []).unwrap();
            #[cfg(unix)]
            fs::set_permissions(&server, fs::Permissions::from_mode(0o700)).unwrap();
            Paths {
                glimmer: String::new(),
                model_12gb: small.into(),
                model_15gb: large.into(),
                llama_server: "llama-server".into(),
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn explicit_save_restores_both_models_and_literal_command_arguments() {
        let fixture = Fixture::new();
        let root = &fixture.0;
        let defaults = fixture.paths();
        let path = fixture.config();
        let mut settings = Settings::from_file(Some(path.clone()), defaults.clone());
        assert!(!path.exists());
        assert!(settings.launch_hint("12gb").contains("local"));
        settings.save(root).unwrap();
        let restored = Settings::from_file(Some(path.clone()), Paths::default());
        #[cfg(unix)]
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        for release in ["12gb", "15gb"] {
            let (folder, server) = restored.selected(root, release).unwrap();
            let endpoint = Endpoint {
                alias: format!("rotquant-qwen4-{release}"),
                port: 8125,
            };
            let cmd = server_command(release, &endpoint, 8192, folder, server).unwrap();
            assert_eq!(cmd.get_program(), "uv");
            let arguments = cmd.get_args().collect::<Vec<_>>();
            let arg =
                |flag: &str| arguments[arguments.iter().position(|&v| v == flag).unwrap() + 1];
            assert_eq!(arg("--model"), root.join(defaults.model(release).unwrap()));
            assert_eq!(arg("--server"), root.join("llama-server"));
            assert_eq!(arg("--digest").len(), 64);
        }
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&fs::read(path).unwrap())
                .unwrap()
                .as_object()
                .unwrap()
                .len(),
            3
        );
    }

    #[test]
    fn one_local_release_is_optional_and_failed_edits_preserve_saved_paths() {
        let fixture = Fixture::new();
        let root = &fixture.0;
        let mut paths = fixture.paths();
        paths.model_15gb.clear();
        let path = fixture.config();
        let mut settings = Settings::from_file(Some(path.clone()), paths.clone());
        settings.save(root).unwrap();
        let baseline = fs::read(&path).unwrap();
        assert_eq!(settings.selected(root, "15gb").unwrap(), (None, None));
        assert!(settings.launch_hint("15gb").contains("download"));
        settings.draft.model_15gb = paths.model_12gb.clone();
        assert!(settings.selected(root, "15gb").is_err());
        assert!(settings.save(root).is_err());
        settings.draft = paths.clone();
        settings.draft.llama_server.clear();
        assert!(settings.save(root).is_err());
        assert_eq!(fs::read(&path).unwrap(), baseline);
        settings.draft = Paths::default();
        settings.save(root).unwrap();
        let restored = Settings::from_file(Some(path), paths);
        assert_eq!(restored.selected(root, "12gb").unwrap(), (None, None));
    }

    #[test]
    fn corrupt_config_and_missing_paths_never_fall_back_to_download() {
        let fixture = Fixture::new();
        let root = &fixture.0;
        let path = fixture.config();
        fs::write(&path, r#"{"unrecognised":"anything"}"#).unwrap();
        let mut settings = Settings::from_file(Some(path.clone()), Paths::default());
        assert!(settings.selected(root, "12gb").is_err());
        settings.draft = fixture.paths();
        settings.save(root).unwrap();
        fs::remove_file(root.join("llama-server")).unwrap();
        assert!(settings.selected(root, "15gb").is_err());
        fs::remove_file(root.join(&settings.active.model_12gb).join("manifest.json")).unwrap();
        assert!(settings.selected(root, "12gb").is_err());
        assert!(!settings.launch_hint("15gb").contains("download"));
    }

    #[cfg(unix)]
    #[test]
    fn links_and_non_executables_are_rejected() {
        use std::os::unix::fs::symlink;
        let fixture = Fixture::new();
        let root = &fixture.0;
        let paths = fixture.paths();
        let exe = root.join("llama-server");
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(paths.checked(root).is_err());
        let target = root.join("server");
        fs::rename(&exe, &target).unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o700)).unwrap();
        symlink(&target, &exe).unwrap();
        assert!(paths.checked(root).is_err());
        symlink(&target, fixture.config()).unwrap();
        let settings = Settings::from_file(Some(fixture.config()), Paths::default());
        assert!(settings.selected(root, "12gb").is_err());
    }

    #[test]
    fn rendering_system_settings_makes_no_files() {
        let fixture = Fixture::new();
        let context = egui::Context::default();
        style::configure(&context);
        let mut settings = Settings::from_file(Some(fixture.config()), Paths::default());
        let _ = context.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.scope(|ui| {
                    ui.set_max_width(570.);
                    settings.show(ui, &fixture.0);
                    assert!(ui.min_rect().width() <= 571., "{:?}", ui.min_rect());
                });
            });
        });
        assert!(!fixture.config().exists());
    }
}
