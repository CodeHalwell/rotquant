//! Local ACP discovery. Never run a probe, package manager or registry command.
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug)]
pub struct Adapter {
    pub name: String,
    pub path: Option<PathBuf>,
    pub args: Vec<String>,
    pub install: String,
}

pub fn discover() -> Vec<Adapter> {
    let home = env::var_os("HOME").map(PathBuf::from);
    let mut dirs: Vec<_> = env::split_paths(&env::var_os("PATH").unwrap_or_default()).collect();
    if let Some(cargo) = env::var_os("CARGO_HOME") {
        dirs.push(PathBuf::from(cargo).join("bin"));
    }
    if let Some(home) = &home {
        dirs.extend([".local/bin", ".cargo/bin", ".npm-global/bin"].map(|p| home.join(p)));
    }
    dirs.extend(["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"].map(PathBuf::from));
    discover_in(home.as_deref(), &dirs)
}

fn discover_in(home: Option<&Path>, dirs: &[PathBuf]) -> Vec<Adapter> {
    let installed = |command: &str| {
        dirs.iter()
            .filter(|p| p.is_absolute() && !p.ends_with("node_modules/.bin"))
            .map(|p| p.join(command))
            .find(|p| executable(p))
    };
    let npm = |name: &str, id: &str, command: &str| Adapter {
        name: name.into(),
        path: installed(command).or_else(|| cached_npm(home?, id, command)),
        args: vec![],
        install: format!("npm install -g @agentclientprotocol/{command}"),
    };
    vec![
        npm("Claude Code", "claude-acp", "claude-agent-acp"),
        npm("Codex", "codex-acp", "codex-acp"),
        Adapter {
            name: "Antigravity".into(),
            path: installed("agy"),
            args: vec!["acp".into()],
            install: "Install the Antigravity CLI from https://antigravity.google/docs/cli/".into(),
        },
    ]
}

fn executable(path: &Path) -> bool {
    let Ok(meta) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        if mode & 0o111 == 0 || mode & 0o002 != 0 {
            return false;
        }
    }
    meta.is_file()
}

// Only parse small, regular metadata files in the expected cache subtree.
fn metadata(path: &Path) -> Option<Value> {
    if path.canonicalize().ok()? != path {
        return None;
    }
    let meta = path.metadata().ok()?;
    if !meta.is_file() || meta.len() > 1024 * 1024 {
        return None;
    }
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn stable_version(version: &str) -> Option<[u32; 3]> {
    let mut parts = version.split('.');
    let v = [
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    ];
    (parts.next().is_none() && version.bytes().all(|b| b == b'.' || b.is_ascii_digit()))
        .then_some(v)
}

fn cached_npm(home: &Path, id: &str, command: &str) -> Option<PathBuf> {
    let home = home.canonicalize().ok()?;
    let cache = home.join(".npm/_npx");
    let package = format!("@agentclientprotocol/{command}");
    let installed = home
        .join("Library/Application Support/codypendent/acp/agents")
        .join(id);
    fs::read_dir(cache)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let hash = entry.file_name();
            let hash = hash.to_str()?;
            if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            let modules = entry.path().join("node_modules");
            let root = modules.join(&package);
            let manifest = metadata(&root.join("package.json"))?;
            let version = manifest["version"].as_str()?;
            let key = stable_version(version)?;
            let bin = modules.join(".bin").join(command);
            if manifest["name"] != package
                || manifest["bin"][command] != "dist/index.js"
                || bin.canonicalize().ok()? != root.join("dist/index.js")
                || !executable(&bin)
            {
                return None;
            }
            // Prefer a version another client installed. Registry listings alone
            // do not demonstrate installation. Ignore command, args and env.
            let pinned = metadata(&installed.join(version).join(".registry-agent.json"))
                .is_some_and(|m| {
                    m["id"] == id
                        && m["version"] == version
                        && m["distribution"]["npx"]["package"] == format!("{package}@{version}")
                });
            Some((pinned, key, bin))
        })
        .max()
        .map(|(_, _, bin)| bin)
}

#[cfg(all(unix, test))]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{
        os::unix::fs::{PermissionsExt, symlink},
        time::SystemTime,
    };

    struct Home(PathBuf);
    impl Home {
        fn new() -> Self {
            let nonce = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = env::temp_dir().join(format!(
                "rq-acp-{}-{:?}-{nonce}",
                std::process::id(),
                std::thread::current().id()
            ));
            fs::create_dir(&root).unwrap();
            Self(root.canonicalize().unwrap())
        }
        fn cache(&self, slot: u64, command: &str, version: &str) -> PathBuf {
            let modules = self.0.join(format!(".npm/_npx/{slot:016x}/node_modules"));
            let name = format!("@agentclientprotocol/{command}");
            let root = modules.join(&name);
            let bin = modules.join(".bin").join(command);
            let target = root.join("dist/index.js");
            program(&target, 0o755);
            let data = json!({"name": name, "version":version,"bin":{(command):"dist/index.js"}});
            fs::write(root.join("package.json"), data.to_string()).unwrap();
            fs::create_dir_all(bin.parent().unwrap()).unwrap();
            symlink(target, &bin).unwrap();
            bin
        }
        fn find(&self) -> Vec<Adapter> {
            discover_in(Some(&self.0), &[])
        }
    }
    impl Drop for Home {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn program(path: &Path, mode: u32) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"fixture").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn installed_commands_precede_cached_packages() {
        let home = Home::new();
        home.cache(1, "codex-acp", "2.1.0");
        let bin = home.0.join(".cargo/bin");
        for command in ["claude-agent-acp", "codex-acp", "agy"] {
            program(&bin.join(command), 0o755);
        }
        let adapters = discover_in(Some(&home.0), std::slice::from_ref(&bin));
        assert_eq!(adapters[0].path, Some(bin.join("claude-agent-acp")));
        assert_eq!(adapters[1].path, Some(bin.join("codex-acp")));
        assert_eq!(adapters[2].path, Some(bin.join("agy")));
        assert!(adapters[0].args.is_empty() && adapters[1].args.is_empty());
        assert_eq!(adapters[2].args, ["acp"]);
    }

    #[test]
    fn cli_names_and_unusable_files_are_not_adapters() {
        let home = Home::new();
        let bin = home.0.join("bin");
        let local = home.0.join("node_modules/.bin");
        for name in ["claude", "codex", "antigravity"] {
            program(&bin.join(name), 0o755);
        }
        program(&bin.join("claude-agent-acp"), 0o600);
        program(&bin.join("codex-acp"), 0o777);
        program(&local.join("codex-acp"), 0o755);
        fs::create_dir(bin.join("agy")).unwrap();
        let choices = discover_in(None, &[bin, local]);
        assert_eq!(choices.len(), 3);
        assert!(
            choices
                .iter()
                .all(|a| a.path.is_none() && !a.install.is_empty())
        );
    }

    #[test]
    fn metadata_only_ranks_an_existing_verified_package() {
        let home = Home::new();
        let pin = home
            .0
            .join("Library/Application Support/codypendent/acp/agents/claude-acp/0.66.0");
        fs::create_dir_all(&pin).unwrap();
        let data = json!({"id":"claude-acp","version":"0.66.0","distribution":{
            "npx":{"package":"@agentclientprotocol/claude-agent-acp@0.66.0","args":["ignored"]}}});
        fs::write(pin.join(".registry-agent.json"), data.to_string()).unwrap();
        assert!(home.find()[0].path.is_none());
        let expected = home.cache(1, "claude-agent-acp", "0.66.0");
        home.cache(2, "claude-agent-acp", "0.99.0");
        home.cache(3, "codex-acp", "1.9.0");
        let newest = home.cache(4, "codex-acp", "1.10.0");
        home.cache(5, "codex-acp", "3.0.0-preview");
        let choices = home.find();
        assert_eq!(choices[0].path, Some(expected));
        assert!(choices[0].args.is_empty());
        assert_eq!(choices[1].path, Some(newest));
    }

    #[test]
    fn cached_links_and_package_identity_must_match() {
        let home = Home::new();
        let bin = home.cache(1, "codex-acp", "1.2.3");
        fs::remove_file(&bin).unwrap();
        let unrelated = home.0.join("other");
        program(&unrelated, 0o755);
        symlink(unrelated, &bin).unwrap();
        let bin = home.cache(2, "codex-acp", "2.3.4");
        let path = bin.canonicalize().unwrap();
        let manifest = path
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("package.json");
        let data = json!({"name":"other","version":"2.3.4","bin":{"codex-acp":"dist/index.js"}});
        fs::write(manifest, data.to_string()).unwrap();
        assert!(home.find()[1].path.is_none());
    }
}
