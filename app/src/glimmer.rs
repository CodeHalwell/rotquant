//! Local RQGLM3D serving. Glimmer uses its own Metal verifier and tokenizer.
use serde_json::{Value, json};
use std::{path::Path, process::Command};

pub const ID: &str = "glimmer-11gb";
pub const ALIAS: &str = "rotquant-glimmer-11gb";
pub const CONTEXT: u32 = 2048;
pub const PACKAGE: u64 = 10_999_463_664;
pub const METAL: u64 = 14_104_605_072;
pub const WORKSPACE: u64 = 2 << 30;

#[derive(Debug, PartialEq)]
pub enum Setup {
    Environment,
    Download(Option<u8>),
    Verify,
    Tokenizer,
    Metal,
}

impl Setup {
    pub fn parse(line: &str) -> Option<Self> {
        Some(match line.strip_prefix("Glimmer setup: ")? {
            "environment" => Self::Environment,
            "download" => Self::Download(None),
            "verify" => Self::Verify,
            "tokenizer" => Self::Tokenizer,
            "metal" => Self::Metal,
            line => {
                let percent = line.strip_prefix("download ")?.parse::<u8>().ok()?;
                if percent > 100 {
                    return None;
                }
                Self::Download(Some(percent))
            }
        })
    }

    pub fn label(&self) -> String {
        match self {
            Self::Environment => "Preparing Glimmer…".into(),
            Self::Download(None) => "Downloading 11 GB…".into(),
            Self::Download(Some(p)) => format!("Downloading 11 GB · {p}%"),
            Self::Verify => "Verifying Glimmer…".into(),
            Self::Tokenizer => "Building tokenizer…".into(),
            Self::Metal => "Loading on Metal…".into(),
        }
    }

    pub fn failure(&self) -> &'static str {
        match self {
            Self::Environment => {
                "Couldn’t prepare Glimmer. Check uv and available disk space in Logs."
            }
            Self::Download(_) => {
                "Glimmer download failed. Check your connection and disk space, then retry Load model. See Logs for details."
            }
            Self::Verify => "Glimmer verification failed. Check Logs and retry Load model.",
            Self::Tokenizer => {
                "Glimmer tokenizer setup failed. Check your network and Xcode command line tools. See Logs for details."
            }
            Self::Metal => "Glimmer could not load. See Logs for tokenizer and Metal diagnostics.",
        }
    }
}

pub fn kv(context: u32) -> u64 {
    u64::from(context) * 27_456
}
pub fn required(context: u32) -> u64 {
    METAL + kv(context) + WORKSPACE
}

pub fn command(
    root: &Path,
    folder: Option<&Path>,
    port: u16,
    context: u32,
) -> Result<Command, String> {
    if !(1..=CONTEXT).contains(&context) {
        return Err("Glimmer uses up to 2,048 tokens including the reply.".into());
    }
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("Glimmer needs Apple silicon and Metal.".into());
    }
    if !root.join("scripts/glimmer_setup.py").is_file() {
        return Err("Glimmer needs the RotQuant checkout. See docs/glimmer_serving.md.".into());
    }
    let mut cmd = Command::new("uv");
    cmd.args([
        "run",
        "--no-project",
        "--python",
        "3.12",
        "python",
        "-Bu",
        "-m",
        "scripts.glimmer_setup",
        "--port",
    ])
    .arg(port.to_string())
    .arg("--context")
    .arg(context.to_string())
    // Machine settings already resolved the environment and saved overrides.
    .env_remove("ROTQUANT_GLIMMER_MODEL")
    .env_remove("ROTQUANT_GLIMMER_REPLAY_DATE")
    .env("OMP_NUM_THREADS", "2")
    .env("VECLIB_MAXIMUM_THREADS", "5");
    if let Some(path) = folder {
        cmd.arg("--model").arg(path);
    }
    // The serial KV8 fixture includes the template's system date in both input hashes.
    #[cfg(test)]
    cmd.env("ROTQUANT_GLIMMER_REPLAY_DATE", "2026-12-20");
    Ok(cmd)
}

// Studio also calls this for comparison and retry requests. Keep Qwen's
// sampler, template overrides and repetition penalties out of the native API.
pub fn request(body: &Value) -> Value {
    let mut result = json!({"messages":body["messages"],"temperature":0});
    if body["max_tokens"].is_u64() {
        result["max_tokens"] = body["max_tokens"].clone();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_recognized_installer_events_reach_chat() {
        assert_eq!(
            Setup::parse("Glimmer setup: download 42").unwrap().label(),
            "Downloading 11 GB · 42%"
        );
        for name in ["environment", "download", "verify", "tokenizer", "metal"] {
            let stage = Setup::parse(&format!("Glimmer setup: {name}")).unwrap();
            assert!(!stage.label().is_empty());
            assert!(stage.failure().contains("Logs"));
        }
        for line in [
            "download 25",
            "Glimmer setup: download 101",
            "Glimmer setup: download 10 account data",
            "Glimmer setup: unfamiliar",
        ] {
            assert_eq!(Setup::parse(line), None);
        }
    }

    #[test]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn studio_bootstraps_glimmer_without_an_explicit_checkpoint() {
        for folder in [None, Some(Path::new("/local model"))] {
            let cmd = command(&crate::root(), folder, 8991, 1536).unwrap();
            assert_eq!(cmd.get_program(), "uv");
            let mut expected = vec![
                "run",
                "--no-project",
                "--python",
                "3.12",
                "python",
                "-Bu",
                "-m",
                "scripts.glimmer_setup",
                "--port",
                "8991",
                "--context",
                "1536",
            ];
            if folder.is_some() {
                expected.extend(["--model", "/local model"]);
            }
            assert_eq!(cmd.get_args().collect::<Vec<_>>(), expected);
            assert!(
                cmd.get_envs()
                    .any(|(name, value)| name == "ROTQUANT_GLIMMER_MODEL" && value.is_none())
            );
        }
    }

    #[test]
    fn glimmer_retains_messages_and_budget_without_llama_sampling_settings() {
        let messages = json!([{"role":"user","content":"Hello!"}]);
        let original = json!({"messages":messages, "temperature":0.7, "dry_multiplier":1.0,
            "max_tokens":512, "chat_template_kwargs":{"enable_thinking":true}, "top_p":0.9});
        assert_eq!(
            request(&original),
            json!({"messages":messages, "max_tokens":512, "temperature":0})
        );
        assert!(
            request(&json!({"messages":messages}))
                .get("max_tokens")
                .is_none()
        );
    }

    #[test]
    fn glimmer_budget_is_independent_of_qwen_context() {
        let mut capacity = crate::hardware::Capacity::default();
        let context = capacity.context();
        capacity.loading(ID, CONTEXT);
        assert_eq!(capacity.context(), context);
        assert_eq!(kv(CONTEXT), 56_229_888);
        assert!(command(Path::new("."), None, 8125, CONTEXT + 1).is_err());
    }
}
