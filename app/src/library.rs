//! References to standalone GGUFs. Opening the library does not touch model
//! volumes. Reinspect a selection immediately before handing it to the server.
use crate::gguf::{self, Info};
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::{
    collections::HashSet,
    env, fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

const VERSION: u32 = 1;
const MAX_JSON: u64 = 4 << 20;
const CHANGED: &str = "The model changed. Forget this entry and add the current GGUF.";

pub fn valid_id(id: &str) -> bool {
    id.strip_prefix("local-").is_some_and(|s| {
        s.len() == 32
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stamp {
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

fn stamp(path: &Path) -> Result<(Stamp, u64), String> {
    let meta = path
        .symlink_metadata()
        .map_err(|e| format!("Cannot access model ({e})."))?;
    if !meta.is_file() {
        return Err("Choose a regular GGUF file, not a link.".into());
    }
    Ok((
        Stamp {
            modified: meta.modified().map_err(|e| e.to_string())?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
        },
        meta.len(),
    ))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub id: String,
    pub path: PathBuf,
    pub info: Info,
    stamp: Stamp,
    #[serde(skip)]
    registry: PathBuf,
}

impl Entry {
    // Stable FNV-1a across Studio launches. This binds a settings key to a
    // specific record and location, not a cryptographic digest of the weights.
    fn key(&self) -> Result<String, String> {
        let bytes =
            serde_json::to_vec(&(VERSION, &self.registry, &self.path, &self.stamp, &self.info))
                .map_err(|e| e.to_string())?;
        let hash = bytes
            .iter()
            .fold(0x6c62272e07bb014262b821756295c58d_u128, |h, &b| {
                (h ^ u128::from(b)).wrapping_mul(0x1000000000000000000013b)
            });
        Ok(format!("local-{hash:032x}"))
    }

    fn inspect(path: &Path, file: &Path) -> Result<Self, String> {
        let before = stamp(path)?;
        let path = path.canonicalize().map_err(|e| e.to_string())?;
        if path
            .to_str()
            .is_none_or(|p| p.chars().any(char::is_control))
        {
            return Err("Choose a UTF-8 path without control characters.".into());
        }
        let info = gguf::inspect(&path)?;
        if info.bytes != before.1 || stamp(&path)? != before {
            return Err(CHANGED.into());
        }
        let mut model = Self {
            id: String::new(),
            path,
            info,
            stamp: before.0,
            registry: file.to_owned(),
        };
        model.id = model.key()?;
        Ok(model)
    }

    pub fn verified_path(&self) -> Result<PathBuf, String> {
        let current = Self::inspect(&self.path, &self.registry)?;
        if self.id != current.id || self.id != self.key()? || self.path != current.path {
            return Err(CHANGED.into());
        }
        Ok(current.path)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry {
    version: u32,
    entries: Vec<Entry>,
}

#[derive(Clone)]
pub struct Library {
    file: PathBuf,
    saved: Option<Vec<u8>>,
    entries: Vec<Entry>,
    error: Option<String>,
}

impl Default for Library {
    fn default() -> Self {
        let home = env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        #[cfg(target_os = "macos")]
        let folder = home.join("Library/Application Support");
        #[cfg(not(target_os = "macos"))]
        let folder = env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".config"));
        Self::open(folder.join("RotQuant/Studio/library.json"))
    }
}

fn read(file: &Path) -> io::Result<Option<Vec<u8>>> {
    if !file.is_absolute() || file.ancestors().skip(1).take(2).any(Path::is_symlink) {
        return Err(io::Error::other("Expected a local settings directory"));
    }
    let meta = match file.symlink_metadata() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    if !meta.is_file() || meta.len() > MAX_JSON {
        return Err(io::Error::other(
            "Expected a regular library file under 4 MiB",
        ));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let mut bytes = Vec::new();
    opts.open(file)?
        .take(MAX_JSON + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != meta.len() {
        return Err(io::Error::other("Library changed during read"));
    }
    Ok(Some(bytes))
}

impl Library {
    pub(crate) fn open(file: PathBuf) -> Self {
        let mut library = Self {
            file,
            saved: None,
            entries: Vec::new(),
            error: None,
        };
        if let Err(e) = library.load() {
            library.error = Some(format!("Could not open the model library ({e})."));
        }
        library
    }

    fn load(&mut self) -> Result<(), String> {
        let Some(bytes) = read(&self.file).map_err(|e| e.to_string())? else {
            return Ok(());
        };
        let mut registry: Registry = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if registry.version != VERSION {
            return Err("Unsupported library version".into());
        }
        let mut ids = HashSet::new();
        let mut paths = HashSet::new();
        for item in &mut registry.entries {
            item.registry = self.file.clone();
            if !item.path.is_absolute()
                || !valid_id(&item.id)
                || item.id != item.key()?
                || !ids.insert(&item.id)
                || !paths.insert(&item.path)
            {
                return Err("Invalid, moved or duplicate model record".into());
            }
        }
        self.entries = registry.entries;
        self.saved = Some(bytes);
        Ok(())
    }

    pub fn list(&self) -> &[Entry] {
        &self.entries
    }
    pub fn get(&self, id: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub fn add(&mut self, path: &Path) -> Result<String, String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        let item = Entry::inspect(path, &self.file)?;
        let id = item.id.clone();
        if let Some(previous) = self.entries.iter().find(|e| e.path == item.path) {
            return if previous.id == id {
                Ok(id)
            } else {
                Err(CHANGED.into())
            };
        }
        if self.get(&id).is_some() {
            return Err("Duplicate model identifier.".into());
        }
        let mut entries = self.entries.clone();
        entries.push(item);
        self.commit(entries)
            .map_err(|e| format!("Could not save the model library ({e})."))?;
        Ok(id)
    }

    pub fn forget(&mut self, id: &str) -> Result<(), String> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        let index = self
            .entries
            .iter()
            .position(|e| e.id == id)
            .ok_or("Unknown local model.")?;
        let mut entries = self.entries.clone();
        entries.remove(index);
        self.commit(entries)
            .map_err(|e| format!("Could not save the model library ({e})."))
    }

    fn commit(&mut self, entries: Vec<Entry>) -> io::Result<()> {
        let next = Registry {
            version: VERSION,
            entries,
        };
        let bytes = serde_json::to_vec_pretty(&next)?;
        if bytes.len() as u64 > MAX_JSON {
            return Err(io::Error::other("Model library exceeds 4 MiB"));
        }
        let folder = self.file.parent().unwrap();
        fs::create_dir_all(folder)?;
        // Serialise competing Studio writers across the atomic file replacement.
        #[cfg(unix)]
        let _guard = {
            let dir = fs::File::open(folder)?;
            dir.try_lock().map_err(io::Error::from)?;
            dir
        };
        if read(&self.file)? != self.saved {
            return Err(io::Error::other("Library changed on disk. Reopen Studio"));
        }
        let temp = self
            .file
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut f = opts.open(&temp)?;
        if let Err(e) = f
            .write_all(&bytes)
            .and_then(|_| f.sync_all())
            .and_then(|_| fs::rename(&temp, &self.file))
        {
            let _ = fs::remove_file(&temp);
            return Err(e);
        }
        self.saved = Some(bytes);
        self.entries = next.entries;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            static N: AtomicU64 = AtomicU64::new(0);
            let root = env::temp_dir().join(format!(
                "rq-library-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            Self(root.canonicalize().unwrap())
        }
        fn file(&self) -> PathBuf {
            self.0.join("Studio/library.json")
        }
        fn library(&self) -> Library {
            Library::open(self.file())
        }
        fn model(&self, path: &str) -> PathBuf {
            let file = self.0.join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(&file, gguf::fixture()).unwrap();
            file
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn same_names_stay_distinct_and_forget_only_removes_the_record() {
        let f = Fixture::new();
        let mut lib = f.library();
        assert!(lib.error().is_none() && !f.file().exists());
        let a = f.model("First folder/tiny.gguf");
        let b = f.model("Second/tiny.gguf");
        let first = lib.add(&a).unwrap();
        assert!(valid_id(&first));
        assert_eq!(lib.add(&a).unwrap(), first);
        let second = lib.add(&b).unwrap();
        assert_ne!(first, second);
        let mut loaded = f.library();
        assert_eq!(loaded.list().len(), 2);
        assert_eq!(loaded.get(&first).unwrap().verified_path().unwrap(), a);
        assert_eq!(loaded.get(&second).unwrap().info.context, Some(4096));
        loaded.forget(&first).unwrap();
        assert_eq!(f.library().list().len(), 1);
        assert_eq!(fs::read(a).unwrap(), gguf::fixture());
        assert!(loaded.forget("12gb").is_err());
        assert_eq!(
            f.library().get(&second).unwrap().verified_path().unwrap(),
            b
        );
    }

    #[test]
    fn stale_or_disconnected_model_does_not_redirect_a_saved_selection() {
        let f = Fixture::new();
        let file = f.model("model.gguf");
        let mut lib = f.library();
        let old = lib.add(&file).unwrap();
        let entry = lib.get(&old).unwrap().clone();
        fs::rename(&file, f.0.join("previous.gguf")).unwrap();
        assert!(f.library().get(&old).unwrap().verified_path().is_err());
        f.model("model.gguf");
        assert!(entry.verified_path().is_err());
        assert!(lib.add(&file).is_err());
        lib.forget(&old).unwrap();
        let replacement = lib.add(&file).unwrap();
        assert_ne!(old, replacement);
        fs::write(&file, b"truncated").unwrap();
        assert!(lib.get(&replacement).unwrap().verified_path().is_err());
        lib.forget(&replacement).unwrap();
        assert_eq!(fs::read(file).unwrap(), b"truncated");
    }

    #[test]
    fn malformed_moved_or_modified_registry_is_not_overwritten() {
        let f = Fixture::new();
        let file = f.model("model.gguf");
        f.library().add(&file).unwrap();
        let raw = fs::read(f.file()).unwrap();
        let moved = f.0.join("other.json");
        fs::write(&moved, &raw).unwrap();
        assert!(Library::open(moved).error().is_some());
        let original: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        for key in [
            "/entries/0/path",
            "/entries/0/id",
            "/entries/0/info/name",
            "/version",
        ] {
            let mut changed = original.clone();
            *changed.pointer_mut(key).unwrap() = serde_json::json!("/redirect.gguf");
            let bytes = serde_json::to_vec(&changed).unwrap();
            fs::write(f.file(), &bytes).unwrap();
            let mut bad = f.library();
            assert!(bad.error().is_some() && bad.list().is_empty());
            assert!(bad.add(&file).is_err());
            assert_eq!(fs::read(f.file()).unwrap(), bytes);
        }
        for s in [
            "",
            "12gb",
            "local-../secret",
            "local-00000000000000000000000000000ABC",
        ] {
            assert!(!valid_id(s));
        }
    }

    #[test]
    fn competing_edit_and_rejected_input_leave_both_states_intact() {
        let f = Fixture::new();
        let mut stale = f.library();
        let id = f.library().add(&f.model("a.gguf")).unwrap();
        assert!(stale.add(&f.model("b.gguf")).is_err());
        assert!(stale.list().is_empty());
        assert!(f.library().get(&id).is_some());
        assert!(f.library().add(&f.file()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn links_never_redirect_payloads_or_registry_writes() {
        use std::os::unix::fs::symlink;
        let f = Fixture::new();
        let file = f.model("model.gguf");
        let link = f.0.join("alias.gguf");
        symlink(&file, &link).unwrap();
        let mut lib = f.library();
        assert!(lib.add(&link).is_err());
        fs::create_dir_all(f.file().parent().unwrap()).unwrap();
        symlink(&file, f.file()).unwrap();
        assert!(f.library().error().is_some());
        assert!(lib.add(&file).is_err());
        assert_eq!(fs::read(file).unwrap(), gguf::fixture());
    }
}
