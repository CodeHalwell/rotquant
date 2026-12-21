//! Local RQGLM3D serving. Glimmer uses its own Metal verifier and tokenizer.
use serde_json::{Value, json};
use std::{path::Path, process::Command};

pub const ID: &str = "glimmer-11gb";
pub const ALIAS: &str = "rotquant-glimmer-11gb";
pub const CONTEXT: u32 = 2048;
pub const PACKAGE: u64 = 10_999_463_664;
pub const METAL: u64 = 14_104_605_072;
pub const WORKSPACE: u64 = 2 << 30;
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
    let python = root.join(".venv/bin/python");
    if !python.is_file() || !root.join("scripts/glimmer_server.py").is_file() {
        return Err("Glimmer needs the RotQuant checkout and its local Python environment. See docs/glimmer_serving.md.".into());
    }
    let mut cmd = Command::new(python);
    cmd.args(["-Bu", "-m", "scripts.glimmer_server", "--port"])
        .arg(port.to_string())
        .arg("--context")
        .arg(context.to_string())
        .env("OMP_NUM_THREADS", "2")
        .env("VECLIB_MAXIMUM_THREADS", "5");
    if let Some(path) = folder {
        cmd.arg("--model").arg(path);
    }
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
