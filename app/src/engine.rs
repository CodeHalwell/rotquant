//! Process ownership and streaming I/O for RotQuant Studio.
//! Only poll on the UI thread. Pipes and HTTP probes run on workers.
use crate::glimmer;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
    thread,
    time::{Duration, Instant},
};

#[path = "machine.rs"]
mod machine;
mod repetition;

pub const GPUS: [&str; 5] = ["T4", "L4", "A100", "G4", "H100"];
pub const DRIVE: &str = "/content/drive/MyDrive/rotquant";
pub const REPETITION_STOP: &str =
    "Generation stopped after a repeating passage. Retry to get a new reply.";

#[derive(Default, Clone, PartialEq, Eq)]
pub enum Volume {
    #[default]
    Runtime,
    Drive,
    Custom(String),
}

#[derive(Default, Clone)]
pub struct Colab {
    pub enabled: bool,
    pub session: String,
    // Selecting Colab alone must never request a new runtime.
    pub new_gpu: Option<&'static str>,
    pub upload_model: bool,
    pub volume_model: Option<String>,
    // Preserve a typed Hub ID or local folder when the mounted source is selected.
    pub(crate) model_draft: String,
    pub weights: bool,
    pub offline: bool,
    pub volume: Volume,
}

fn valid_name(name: &str) -> bool {
    name.len() <= 96
        && name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl Colab {
    pub fn existing_session(&self) -> Result<&str, String> {
        let name = self.session.trim();
        if !self.enabled || self.new_gpu.is_some() || !valid_name(name) {
            return Err("Enter an existing Colab session name.".into());
        }
        Ok(name)
    }

    pub fn volume_path(&self) -> Result<Option<&str>, String> {
        let path = match &self.volume {
            Volume::Runtime => return Ok(None),
            Volume::Drive => DRIVE,
            Volume::Custom(path) => path.as_str(),
        };
        self.existing_session()?;
        // Colab checks the real mount. A local directory with this name
        // provides no evidence that a remote volume is attached.
        let mut parts = path.split('/');
        if parts.next() != Some("")
            || !matches!(parts.next(), Some("content" | "mnt"))
            || parts.clone().count() < 2
            || path.chars().count() > 512
            || path.contains('\\')
            || parts.any(|p| {
                matches!(p, "" | "." | "..") || p.trim() != p || p.chars().any(char::is_control)
            })
        {
            return Err("Use a folder on a mount, such as /mnt/data/rotquant.".into());
        }
        Ok(Some(path))
    }
}

#[derive(Default, Clone)]
pub struct Run {
    pub recipe: String,
    pub model: String,
    pub data: String,
    pub holdout_data: String,
    pub output_root: String,
    pub cache_dir: String,
    pub holdout_ledger: String,
    pub tiers: Vec<String>,
    pub rounds: u32,
    pub confirm: bool,
    pub offline: bool,
    pub colab: Colab,
}

impl Run {
    pub fn use_volume_model(&mut self, selected: bool) {
        if selected == self.colab.volume_model.is_some() {
            return;
        }
        self.colab.upload_model = false;
        if selected {
            self.colab.model_draft = std::mem::take(&mut self.model);
            self.colab.volume_model = Some(String::new());
        } else {
            self.colab.volume_model = None;
            self.model = std::mem::take(&mut self.colab.model_draft);
        }
    }

    pub fn volume_model_path(&self) -> Result<Option<String>, String> {
        let Some(name) = self
            .colab
            .volume_model
            .as_deref()
            .filter(|_| self.colab.enabled)
        else {
            return Ok(None);
        };
        if self.colab.upload_model || !self.model.trim().is_empty() {
            return Err("Choose only one source for the Colab model.".into());
        }
        let volume = self
            .colab
            .volume_path()?
            .ok_or("Choose an existing mounted volume.")?;
        if !valid_name(name) {
            return Err("Enter a folder name of up to 96 characters. Start with a letter or digit and use only A–Z, a–z, 0–9, dot, dash or underscore.".into());
        }
        Ok(Some(format!("{volume}/models/{name}")))
    }

    pub fn check_volume_model(&self, study: bool) -> Result<(), String> {
        if self.volume_model_path()?.is_some() && study && self.data.trim().is_empty() {
            return Err("Select a development file for this offline mounted model.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Job,
    Server,
    Chat,
    Storage,
    Mount,
}

#[derive(Debug)]
pub enum Event {
    Log(Kind, String),
    Ready(String),
    Result(Value),
    Storage(Value),
    Reasoning(String),
    Delta(String),
    Usage(Value),
    Finished(Kind, bool, String),
}

fn colab_command(action: &str) -> Command {
    let mut cmd = Command::new("uv");
    cmd.args(["run", "--no-sync", "python", "-m", "rotquant.colab", action])
        .env("PYTHONUNBUFFERED", "1");
    cmd
}

fn storage_command(options: &Colab, mount: bool) -> Result<Command, String> {
    let mut cmd = colab_command("storage");
    cmd.args(["--session", options.existing_session()?]);
    if let Some(path) = options.volume_path()? {
        cmd.args(["--volume", path]);
    }
    if mount {
        if options.volume != Volume::Drive {
            return Err("Choose Google Drive before requesting access.".into());
        }
        cmd.args(["--mount-drive", "--interactive"]);
    }
    Ok(cmd)
}

fn mount_line(root: &Path, uv: &Path, options: &Colab) -> Result<String, String> {
    fn quote(value: &std::ffi::OsStr) -> Result<String, String> {
        let text = value
            .to_str()
            .filter(|s| !s.chars().any(char::is_control))
            .ok_or("Terminal requires a single-line UTF-8 path.")?;
        Ok(format!("'{}'", text.replace('\'', "'\\''")))
    }
    if !root.is_absolute() || !uv.is_absolute() {
        return Err("Expected absolute paths to RotQuant and uv.".into());
    }
    let uv_dir = uv.parent().ok_or("Choose the uv executable.")?;
    let cmd = storage_command(options, true)?;
    let args = cmd.get_args().map(quote).collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "cd -- {} && PATH={}:\"$PATH\" {} {}",
        quote(root.as_os_str())?,
        quote(uv_dir.as_os_str())?,
        quote(uv.as_os_str())?,
        args.join(" ")
    ))
}

#[cfg(target_os = "macos")]
fn terminal_file(line: &str) -> io::Result<PathBuf> {
    use std::{fs::OpenOptions, os::unix::fs::OpenOptionsExt, time::SystemTime};
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "RotQuant-Drive-{}-{nonce}.command",
        std::process::id()
    ));
    let mut script = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o700)
        .open(&path)?;
    // Terminal handles Google consent directly. The file contains no credentials.
    if let Err(e) = writeln!(script, "#!/bin/bash\n/bin/rm -f -- \"$0\"\n{line}") {
        let _ = std::fs::remove_file(&path);
        return Err(e);
    }
    Ok(path)
}

fn reconnect_command(receipt: &Path, weights: bool) -> Result<Command, String> {
    if !receipt.is_file() {
        return Err("Choose the receipt.json saved by the original Colab run.".into());
    }
    let mut cmd = colab_command("resume");
    cmd.arg(receipt);
    if weights {
        cmd.arg("--weights");
    }
    Ok(cmd)
}

fn restore_command(receipt: &Path, options: &Colab) -> Result<Command, String> {
    let mut cmd = reconnect_command(receipt, options.weights)?;
    // The receipt identifies the archive. Never redirect to the currently
    // selected destination, or reuse these flags in normal history reconnects.
    cmd.args(["--restore-session", options.existing_session()?]);
    Ok(cmd)
}

fn colab_run(root: &Path, recipe: &Path, run: &Run, study: bool) -> Result<Command, String> {
    let options = &run.colab;
    let mut cmd = colab_command("run");
    cmd.arg(recipe);
    if let Some(gpu) = options.new_gpu {
        if !GPUS.contains(&gpu) {
            return Err("Choose a supported GPU.".into());
        }
        cmd.args(["--new-gpu", gpu]);
    } else {
        cmd.args(["--session", options.existing_session()?]);
    }
    if let Some(path) = options.volume_path()? {
        cmd.args(["--volume", path]);
    }
    run.check_volume_model(study)?;
    if let Some(name) = &options.volume_model {
        cmd.args(["--volume-model", name]);
    }
    let model = run.model.trim();
    let local = !model.is_empty()
        && (Path::new(model).is_absolute()
            || ["~/", "./", "../"].iter().any(|p| model.starts_with(p))
            || root.join(model).is_dir());
    if local && !options.upload_model {
        return Err("Enable local model upload or enter a Hugging Face model ID.".into());
    }
    if options.upload_model && (local || model.is_empty()) {
        cmd.arg("--upload-model");
    }
    if study && options.weights {
        cmd.arg("--weights");
    }
    Ok(cmd)
}

fn run_command(root: &Path, run: &Run, study: bool) -> Result<Command, String> {
    let recipe = root.join(run.recipe.trim());
    if run.recipe.trim().is_empty() || !recipe.is_file() {
        return Err("Choose a local recipe JSON file.".into());
    }
    let remote = run.colab.enabled;
    let mut cmd = if remote {
        colab_run(root, &recipe, run, study)?
    } else {
        let mut cmd = Command::new("uv");
        cmd.args(["run", "--no-sync", "rotquant"])
            .arg(if study { "study" } else { "recipe" })
            .arg(recipe)
            .env("PYTHONUNBUFFERED", "1");
        cmd
    };
    for (name, value) in [
        ("--model", &run.model),
        ("--data", &run.data),
        ("--holdout-data", &run.holdout_data),
        ("--output-root", &run.output_root),
        ("--cache-dir", &run.cache_dir),
        ("--holdout-ledger", &run.holdout_ledger),
    ] {
        if remote
            && (name == "--cache-dir" || (name == "--holdout-data" && !(study && run.confirm)))
        {
            continue;
        }
        let value = value.trim();
        if !value.is_empty() {
            // Keep even flag-shaped filenames within a single option argument.
            cmd.arg(format!("{name}={value}"));
        }
    }
    let offline = if remote {
        run.colab.offline || run.colab.volume_model.is_some()
    } else {
        run.offline
    };
    if offline {
        cmd.arg("--offline");
    }
    if study {
        const TIERS: [&str; 7] = ["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "RQ8"];
        if run.tiers.is_empty()
            || run
                .tiers
                .iter()
                .enumerate()
                .any(|(i, t)| !TIERS.contains(&t.as_str()) || run.tiers[..i].contains(t))
        {
            return Err("Choose one or more distinct RQ tiers.".into());
        }
        if !(1..=32).contains(&run.rounds) {
            return Err("Choose 1 to 32 rounds per tier.".into());
        }
        cmd.arg("--tiers")
            .arg(run.tiers.join(","))
            .arg("--rounds")
            .arg(run.rounds.to_string());
        if run.confirm {
            cmd.arg("--confirm");
        }
    } else {
        cmd.arg("--plan-only");
    }
    Ok(cmd)
}

#[derive(Clone)]
struct Endpoint {
    alias: String,
    port: u16,
}

impl Endpoint {
    fn base(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    fn get(&self, path: &str) -> Option<Value> {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let timeout = Duration::from_millis(800);
        let mut socket = TcpStream::connect_timeout(&addr, timeout).ok()?;
        socket.set_read_timeout(Some(timeout)).ok()?;
        socket.set_write_timeout(Some(timeout)).ok()?;
        write!(
            socket,
            "GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            self.port
        )
        .ok()?;
        let mut response = String::new();
        socket.take(1 << 20).read_to_string(&mut response).ok()?;
        let (head, body) = response.split_once("\r\n\r\n")?;
        if head.split_whitespace().nth(1)? != "200" {
            return None;
        }
        serde_json::from_str(body).ok()
    }

    fn ready(&self) -> bool {
        self.get("/health").is_some_and(|v| v["status"] == "ok")
            && self.get("/v1/models").is_some_and(|v| {
                v["data"]
                    .as_array()
                    .is_some_and(|items| items.iter().any(|m| m["id"] == self.alias))
            })
    }

    fn chat(&self, mut body: Value) -> (Command, Vec<u8>) {
        if self.alias == glimmer::ALIAS {
            body = glimmer::request(&body);
        }
        let mut cmd = Command::new("curl");
        // Ignore .curlrc and ambient proxies. Keep prompts off the process command line.
        cmd.args([
            "--disable",
            "--noproxy",
            "*",
            "--proto",
            "=http",
            "--silent",
            "--show-error",
            "--no-buffer",
            "--fail-with-body",
            "--max-time",
            "600",
            "--connect-timeout",
            "3",
            "--header",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
        ])
        .arg(format!("{}/chat/completions", self.base()));
        body["model"] = json!(self.alias);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        (cmd, body.to_string().into_bytes())
    }
}

fn free_port(start: u16) -> io::Result<u16> {
    for port in start..=start.saturating_add(31) {
        match TcpListener::bind((Ipv4Addr::LOCALHOST, port)) {
            Ok(_) => return Ok(port),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => (),
            Err(e) => return Err(e),
        }
    }
    Ok(TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?
        .local_addr()?
        .port())
}

pub fn release_digest(model: &str) -> Result<&'static str, String> {
    // Fixed independently of the selected local folder.
    match model {
        "12gb" => Ok("3118aaf96126ef05f11529389816c7961ca64ab23d9f2355928d82b0e4871c22"),
        "15gb" => Ok("19818dc99372200949b0aa936dbaa129e73aa0d4c5c71a8d4083fbf2d14f8ccb"),
        _ => Err("Select the published 12gb or 15gb release.".into()),
    }
}

fn server_command(
    model: &str,
    endpoint: &Endpoint,
    context: u32,
    local_model: Option<PathBuf>,
    local_server: Option<PathBuf>,
) -> Result<Command, String> {
    // Mirror scripts.qwen4_chat.RELEASES. Never derive the trusted digest
    // from an unverified checkpoint, even when the user supplies its path.
    let digest = release_digest(model)?;
    let mut cmd = match (local_model, local_server) {
        (Some(folder), Some(server)) => {
            let mut command = Command::new("uv");
            command
                .args([
                    "run",
                    "--no-sync",
                    "python",
                    "-m",
                    "scripts.qwen4_hybrid",
                    "serve",
                    "--model",
                ])
                .arg(folder)
                .args(["--digest", digest, "--server"])
                .arg(server)
                .arg("--alias")
                .arg(&endpoint.alias)
                .args(["--decode-threads", "2", "--reasoning-budget", "512"]);
            command
        }
        (Some(_), None) => return Err("Choose a patched llama-server in System.".into()),
        (None, _) => {
            let mut command = Command::new("bash");
            command.args(["./run.sh", "--model", model, "--api-only", "--no-open"]);
            command
        }
    };
    cmd.env("ROTQUANT_STUDIO_MEMORY_LOG", "1")
        .arg("--ctx-size")
        .arg(context.to_string())
        .arg("--port")
        .arg(endpoint.port.to_string());
    Ok(cmd)
}

// A bounded queue keeps a noisy server from exhausting memory if the UI sleeps.
enum Notice {
    Send(Event),
    Failed(String),
    StreamEnd,
}

fn send(tx: &SyncSender<Notice>, event: Event) -> io::Result<()> {
    tx.send(Notice::Send(event))
        .map_err(|_| io::ErrorKind::BrokenPipe.into())
}

fn logs(pipe: impl Read, kind: Kind, tx: &SyncSender<Notice>) -> io::Result<()> {
    for line in BufReader::new(pipe).split(b'\n') {
        let bytes = line?;
        let text = String::from_utf8_lossy(&bytes);
        if !text.trim().is_empty() {
            send(tx, Event::Log(kind, text.trim_end().to_owned()))?;
        }
    }
    Ok(())
}

fn result(pipe: impl Read, kind: Kind, tx: &SyncSender<Notice>) -> io::Result<()> {
    let mut json = Vec::new();
    for line in BufReader::new(pipe).split(b'\n') {
        let bytes = line?;
        if json.is_empty() && !bytes.trim_ascii_start().starts_with(b"{") {
            send(
                tx,
                Event::Log(kind, String::from_utf8_lossy(&bytes).into_owned()),
            )?;
            continue;
        }
        if json.len() + bytes.len() > 32 * 1024 * 1024 {
            return Err(io::Error::other(
                "Study summary exceeds 32 MiB. Open study.json in the run directory.",
            ));
        }
        json.extend_from_slice(&bytes);
        json.push(b'\n');
    }
    let value: Value = serde_json::from_slice(&json)
        .map_err(|e| io::Error::other(format!("No readable RotQuant result ({e})")))?;
    send(
        tx,
        if kind == Kind::Storage {
            Event::Storage(value)
        } else {
            Event::Result(value)
        },
    )
}

fn guarded_delta(
    tx: &SyncSender<Notice>,
    guard: &mut repetition::Guard,
    text: &str,
    event: fn(String) -> Event,
) -> io::Result<()> {
    // Preserve the same partial reply even if a server batches the entire loop
    // into one delta. Never feed the stop explanation into assistant history.
    if let Some(end) = guard.push(text) {
        send(tx, event(text[..end].to_owned()))?;
        return Err(io::Error::other(REPETITION_STOP));
    }
    send(tx, event(text.to_owned()))
}

fn stream(pipe: impl Read, tx: &SyncSender<Notice>, started: Instant) -> io::Result<()> {
    let mut first_delta = None;
    let mut first_answer = None;
    let mut thinking = repetition::Guard::default();
    let mut answer = repetition::Guard::default();
    let mut stats = serde_json::Map::new();
    for line in BufReader::new(pipe).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') || line.starts_with("event:") {
            continue;
        }
        let data = line.strip_prefix("data:").unwrap_or(line).trim();
        if data == "[DONE]" {
            if first_answer.is_none() {
                return Err(io::Error::other(
                    "The model returned no answer text. Check the token limit and retry.",
                ));
            }
            stats.insert(
                "client".into(),
                json!({
                    "first_delta_ms": first_delta,
                    "first_answer_ms": first_answer,
                    "elapsed_ms": started.elapsed().as_secs_f64() * 1000.,
                }),
            );
            send(tx, Event::Usage(Value::Object(stats)))?;
            let _ = tx.send(Notice::StreamEnd);
            return Ok(());
        }
        let item: Value = serde_json::from_str(data)
            .map_err(|_| io::Error::other("Invalid local chat response"))?;
        if let Some(err) = item.get("error") {
            return Err(io::Error::other(
                err["message"]
                    .as_str()
                    .unwrap_or("Local chat failed")
                    .to_owned(),
            ));
        }
        // Usage and timings may arrive in separate final events.
        for key in ["usage", "timings"] {
            if item[key].is_object() {
                stats.insert(key.to_owned(), item[key].clone());
            }
        }
        let choice = &item["choices"][0];
        if let Some(reason) = choice["finish_reason"].as_str()
            && matches!(reason, "stop" | "length" | "tool_calls" | "content_filter")
        {
            stats.insert("finish".into(), json!(reason));
        }
        let delta = &choice["delta"];
        let now = started.elapsed().as_secs_f64() * 1000.;
        if let Some(text) = ["reasoning_content", "reasoning"]
            .iter()
            .find_map(|&key| delta[key].as_str().filter(|v| !v.is_empty()))
        {
            first_delta.get_or_insert(now);
            guarded_delta(tx, &mut thinking, text, Event::Reasoning)?;
        }
        if let Some(content) = delta["content"].as_str().filter(|v| !v.is_empty()) {
            first_delta.get_or_insert(now);
            if !content.trim().is_empty() {
                first_answer.get_or_insert(now);
            }
            guarded_delta(tx, &mut answer, content, Event::Delta)?;
        }
    }
    Err(io::Error::other("Chat ended before the completion marker."))
}

fn worker(
    tx: SyncSender<Notice>,
    f: impl FnOnce(&SyncSender<Notice>) -> io::Result<()> + Send + 'static,
) {
    thread::spawn(move || {
        if let Err(err) = f(&tx) {
            let _ = tx.send(Notice::Failed(err.to_string()));
        }
    });
}

struct Task {
    child: Child,
    pipe: Receiver<Notice>,
    status: Option<ExitStatus>,
    stopping: Option<Instant>,
    error: Option<String>,
    completed: bool,
    colab_client: bool,
    receipt: Option<PathBuf>,
}

impl Task {
    fn spawn(
        kind: Kind,
        root: &Path,
        mut command: Command,
        body: Option<Vec<u8>>,
    ) -> Result<Self, String> {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let started = Instant::now();
        let mut child = command
            .current_dir(root)
            .stdin(if body.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                format!(
                    "Could not launch {} ({e})",
                    command.get_program().to_string_lossy()
                )
            })?;
        let (tx, pipe) = mpsc::sync_channel(1024);
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        if let Some(bytes) = body {
            let mut input = child.stdin.take().unwrap();
            worker(tx.clone(), move |_| input.write_all(&bytes));
        }
        worker(tx.clone(), move |tx| logs(stderr, kind, tx));
        worker(tx, move |tx| match kind {
            Kind::Server | Kind::Mount => logs(stdout, kind, tx),
            Kind::Job | Kind::Storage => result(stdout, kind, tx),
            Kind::Chat => stream(stdout, tx, started),
        });
        Ok(Self {
            child,
            pipe,
            status: None,
            stopping: None,
            error: None,
            completed: matches!(kind, Kind::Server | Kind::Mount),
            colab_client: false,
            receipt: None,
        })
    }

    fn signal(&mut self, force: bool) {
        if self.status.is_some() {
            return;
        }
        #[cfg(unix)]
        {
            let pid = self.child.id() as libc::pid_t;
            // SAFETY: spawn created this group. Do not reap its leader before the
            // final signal, so this PID cannot be reused for an unrelated process.
            if pid > 1
                && unsafe { libc::killpg(pid, if force { libc::SIGKILL } else { libc::SIGTERM }) }
                    == 0
            {
                return;
            }
        }
        let _ = self.child.kill();
    }

    fn stop(&mut self) {
        if self.stopping.is_none() && self.status.is_none() {
            self.stopping = Some(Instant::now());
            self.signal(false);
        }
    }

    // Keep the UI responsive even if a child floods stderr.
    fn poll(&mut self, kind: Kind, events: &mut Vec<Event>) -> bool {
        if self.status.is_none() {
            if let Some(stamp) = self.stopping {
                if stamp.elapsed() < Duration::from_millis(600) {
                    return false;
                }
                self.signal(true);
            }
            match self.child.try_wait() {
                Ok(status) => self.status = status,
                Err(e) => {
                    self.error = Some(format!("Cannot check {kind:?} ({e})"));
                    self.stop();
                }
            }
        }
        let mut drained = false;
        for _ in 0..256 {
            match self.pipe.try_recv() {
                Ok(_) if self.stopping.is_some() => (),
                Ok(Notice::Failed(error)) => {
                    self.error.get_or_insert(error);
                    if kind == Kind::Chat {
                        // Close curl's connection even if the server stops writing.
                        // A manual stop would replace the stream error with "Stopped".
                        self.signal(true);
                    }
                }
                Ok(Notice::Send(event)) => {
                    if self.colab_client
                        && self.receipt.is_none()
                        && let Event::Log(Kind::Job, line) = &event
                        && let Some(path) = line.strip_prefix("Submitted to Colab. Reconnect with ")
                    {
                        self.receipt = Some(PathBuf::from(path));
                    }
                    if matches!(event, Event::Result(_) | Event::Storage(_)) {
                        self.completed = true;
                    }
                    events.push(event);
                }
                Ok(Notice::StreamEnd) => self.completed = true,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    drained = true;
                    break;
                }
            }
        }
        let Some(status) = self.status else {
            return false;
        };
        if !drained && self.stopping.is_none() {
            return false;
        }
        if self.colab_client && self.stopping.is_some() {
            events.push(Event::Finished(
                kind,
                true,
                "Detached from Colab. Reconnect with the saved receipt.json.".into(),
            ));
            return true;
        }
        let ok =
            self.stopping.is_none() && status.success() && self.error.is_none() && self.completed;
        let message = if self.stopping.is_some() {
            "Stopped".to_string()
        } else if let Some(err) = self.error.take() {
            err
        } else if !status.success() {
            format!("{kind:?} exited with {status}")
        } else if !self.completed {
            "No complete result received".into()
        } else if kind == Kind::Mount {
            "Opened Drive setup in Terminal. Check storage after authorising access.".into()
        } else {
            "Completed".into()
        };
        events.push(Event::Finished(kind, ok, message));
        true
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        if self.status.is_none() {
            self.signal(true);
            let _ = self.child.wait();
        }
    }
}

type PendingServer = Receiver<Result<(Command, Endpoint), String>>;
fn generic_command(server: &Path, path: &Path, context: u32, endpoint: &Endpoint) -> Command {
    let mut cmd = Command::new(server);
    for (name, _) in std::env::vars_os() {
        let key = name.to_string_lossy();
        if key.starts_with("LLAMA_ARG_") || key.starts_with("RQ4_") {
            cmd.env_remove(name);
        }
    }
    cmd.arg("--model")
        .arg(path)
        .args([
            "--host",
            "127.0.0.1",
            "--cors-origins",
            "localhost",
            "--parallel",
            "1",
            "--no-warmup",
            "--verbosity",
            "4",
            "--alias",
        ])
        .arg(&endpoint.alias)
        .arg("--ctx-size")
        .arg(context.to_string())
        .arg("--port")
        .arg(endpoint.port.to_string());
    cmd
}

pub struct Engine {
    checking: Option<PendingServer>,
    root: PathBuf,
    machine: machine::Settings,
    tasks: HashMap<Kind, Task>,
    endpoint: Option<Endpoint>,
    ready: bool,
    probe: Option<Receiver<bool>>,
    next_probe: Instant,
}

impl Engine {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            checking: None,
            machine: machine::Settings::load(),
            tasks: HashMap::new(),
            endpoint: None,
            ready: false,
            probe: None,
            next_probe: Instant::now(),
        }
    }

    pub fn active(&self, kind: Kind) -> bool {
        (kind == Kind::Server && self.checking.is_some()) || self.tasks.contains_key(&kind)
    }
    pub fn ready(&self) -> bool {
        self.ready
    }
    pub fn machine_settings(&mut self, ui: &mut eframe::egui::Ui) {
        self.machine.show(ui, &self.root);
    }
    pub fn launch_hint(&self, model: &str) -> &'static str {
        if model == glimmer::ID {
            return "Native Metal · 7.7 MB hidden-state draft. Auto-detect the local checkpoint or choose a folder in System.";
        }
        if crate::library::valid_id(model) {
            return "Studio checks the local GGUF and starts llama-server with its model template.";
        }
        self.machine.launch_hint(model)
    }

    pub fn local_model(&self, release: &str) -> Result<(), String> {
        if release == glimmer::ID {
            self.machine.glimmer_folder(&self.root)?;
            return Ok(());
        }
        if crate::library::valid_id(release) {
            self.machine.generic_server(&self.root)?;
            return Ok(());
        }
        let (folder, server) = self.machine.selected(&self.root, release)?;
        if folder.is_none() || server.is_none() {
            return Err(
                "Select the local checkpoints and a patched server in System first.".into(),
            );
        }
        Ok(())
    }

    pub fn start_gguf(
        &mut self,
        entry: &crate::library::Entry,
        context: u32,
    ) -> Result<(), String> {
        if self.active(Kind::Server) || self.active(Kind::Chat) {
            return Err("Unload the current model before switching.".into());
        }
        if !crate::library::valid_id(&entry.id)
            || !(1..=131_072).contains(&context)
            || entry.info.context.is_some_and(|max| context > max)
        {
            return Err("Check the model identity and native context length.".into());
        }
        let server = self.machine.generic_server(&self.root)?;
        let entry = entry.clone();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(entry.verified_path().and_then(|path| {
                let port =
                    free_port(8125).map_err(|e| format!("Cannot bind local server ({e})"))?;
                let endpoint = Endpoint {
                    alias: format!("rotquant-{}", entry.id),
                    port,
                };
                Ok((
                    generic_command(&server, &path, context, &endpoint),
                    endpoint,
                ))
            }));
        });
        self.checking = Some(rx);
        Ok(())
    }

    fn launch(&mut self, kind: Kind, cmd: Command, input: Option<Vec<u8>>) -> Result<(), String> {
        if self.active(kind) {
            return Err(format!("{kind:?} is already running."));
        }
        let task = Task::spawn(kind, &self.root, cmd, input)?;
        self.tasks.insert(kind, task);
        Ok(())
    }

    fn launch_job(&mut self, cmd: Command, colab: bool) -> Result<(), String> {
        self.launch(Kind::Job, cmd, None)?;
        self.tasks.get_mut(&Kind::Job).unwrap().colab_client = colab;
        Ok(())
    }

    pub fn remote_job(&self) -> bool {
        self.tasks
            .get(&Kind::Job)
            .is_some_and(|task| task.colab_client)
    }

    pub fn receipt(&self) -> Option<&Path> {
        self.tasks.get(&Kind::Job)?.receipt.as_deref()
    }

    pub fn prepare_example(&mut self) -> Result<(), String> {
        let mut cmd = Command::new("uv");
        cmd.args([
            "run",
            "--offline",
            "--no-sync",
            "python",
            "-m",
            "scripts.studio_example",
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("OMP_NUM_THREADS", "1");
        self.launch_job(cmd, false)
    }

    pub fn start_smoke(&mut self, run: &Run) -> Result<(), String> {
        if run.colab.enabled
            || run.model.trim().is_empty()
            || !self.root.join(run.model.trim()).is_dir()
        {
            return Err(
                "Choose a local Transformers model folder for the offline CPU check.".into(),
            );
        }
        let mut cmd = Command::new("uv");
        cmd.args([
            "run",
            "--no-sync",
            "rotquant",
            "recipe",
            "recipes/local-smoke.json",
            "--smoke",
            "--offline",
        ])
        .arg(format!("--model={}", run.model.trim()))
        .env("PYTHONUNBUFFERED", "1")
        .env("HF_HUB_OFFLINE", "1");
        for (flag, value) in [
            ("--output-root", &run.output_root),
            ("--cache-dir", &run.cache_dir),
        ] {
            if !value.trim().is_empty() {
                cmd.arg(format!("{flag}={}", value.trim()));
            }
        }
        self.launch_job(cmd, false)
    }

    pub fn start_plan(&mut self, run: &Run) -> Result<(), String> {
        self.launch_job(run_command(&self.root, run, false)?, run.colab.enabled)
    }

    pub fn start_study(&mut self, run: &Run) -> Result<(), String> {
        self.launch_job(run_command(&self.root, run, true)?, run.colab.enabled)
    }

    pub fn reconnect(&mut self, receipt: &Path, weights: bool) -> Result<(), String> {
        let path = self.root.join(receipt);
        self.resume(reconnect_command(&path, weights)?, path)
    }

    pub fn restore(&mut self, receipt: &Path, options: &Colab) -> Result<(), String> {
        let path = self.root.join(receipt);
        self.resume(restore_command(&path, options)?, path)
    }

    fn resume(&mut self, cmd: Command, path: PathBuf) -> Result<(), String> {
        self.launch_job(cmd, true)?;
        self.tasks.get_mut(&Kind::Job).unwrap().receipt = Some(path);
        Ok(())
    }

    pub fn check_storage(&mut self, options: &Colab) -> Result<(), String> {
        self.launch(Kind::Storage, storage_command(options, false)?, None)
    }

    pub fn mount_line(&self, options: &Colab) -> Result<String, String> {
        let uv = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .filter(|p| p.is_absolute())
            .map(|p| p.join("uv"))
            .find(|p| p.is_file())
            .ok_or("Install uv or use the notebook cell.")?;
        mount_line(&self.root, &uv, options)
    }

    #[cfg(target_os = "macos")]
    pub fn mount_drive(&mut self, options: &Colab) -> Result<(), String> {
        let file = terminal_file(&self.mount_line(options)?).map_err(|e| e.to_string())?;
        let mut cmd = Command::new("/usr/bin/open");
        cmd.args(["-a", "Terminal"]).arg(&file);
        if let Err(e) = self.launch(Kind::Mount, cmd, None) {
            let _ = std::fs::remove_file(file);
            return Err(e);
        }
        Ok(())
    }

    pub fn start_server_with_context(&mut self, model: &str, context: u32) -> Result<(), String> {
        if model == glimmer::ID {
            let folder = self.machine.glimmer_folder(&self.root)?;
            let port = free_port(8125).map_err(|e| format!("Cannot bind local server ({e})"))?;
            let cmd = glimmer::command(&self.root, folder.as_deref(), port, context)?;
            return self.launch_server(
                cmd,
                Endpoint {
                    alias: glimmer::ALIAS.into(),
                    port,
                },
            );
        }
        if !matches!(model, "12gb" | "15gb") {
            return Err("Select the published 12gb or 15gb release.".into());
        }
        if !(1024..=131_072).contains(&context) {
            return Err("Choose a context between 1,024 and 131,072 tokens.".into());
        }
        let (folder, server) = self.machine.selected(&self.root, model)?;
        let port = free_port(8125).map_err(|e| format!("Cannot bind local server ({e})"))?;
        let endpoint = Endpoint {
            alias: format!("rotquant-qwen4-{model}"),
            port,
        };
        let cmd = server_command(model, &endpoint, context, folder, server)?;
        self.launch_server(cmd, endpoint)
    }
    fn launch_server(&mut self, cmd: Command, endpoint: Endpoint) -> Result<(), String> {
        self.launch(Kind::Server, cmd, None)?;
        self.endpoint = Some(endpoint);
        self.ready = false;
        self.probe = None;
        self.next_probe = Instant::now() + Duration::from_millis(500);
        Ok(())
    }

    pub fn chat(&mut self, request: Value) -> Result<(), String> {
        let endpoint = self
            .endpoint
            .as_ref()
            .filter(|_| self.ready)
            .ok_or("Start the model and wait for it to load.")?;
        let messages = request["messages"]
            .as_array()
            .ok_or("Missing chat messages.")?;
        if messages.is_empty()
            || messages.iter().any(|m| {
                !matches!(m["role"].as_str(), Some("system" | "user" | "assistant"))
                    || !m["content"].is_string()
            })
        {
            return Err("Expected chat messages with a role and text content.".into());
        }
        let (cmd, body) = endpoint.chat(request);
        self.launch(Kind::Chat, cmd, Some(body))
    }

    pub fn stop(&mut self, kind: Kind) {
        if kind == Kind::Job && self.remote_job() && self.receipt().is_none() {
            // Until submission is acknowledged the client is still staging the remote worker.
            return;
        }
        if kind == Kind::Server {
            if self.checking.is_some() {
                let (tx, rx) = mpsc::channel();
                let _ = tx.send(Err("Stopped".to_owned()));
                self.checking = Some(rx);
            }
            self.ready = false;
            self.probe = None;
            self.endpoint = None;
            self.stop(Kind::Chat);
        }
        if let Some(task) = self.tasks.get_mut(&kind) {
            task.stop();
        }
    }

    fn check_ready(&mut self, events: &mut Vec<Event>) {
        let Some(endpoint) = self.endpoint.as_ref() else {
            return;
        };
        if self.ready {
            return;
        }
        if let Some(probe) = self.probe.as_ref() {
            match probe.try_recv() {
                Ok(true) => {
                    self.ready = true;
                    self.probe = None;
                    events.push(Event::Ready(endpoint.base()));
                }
                Err(TryRecvError::Empty) => (),
                _ => {
                    self.probe = None;
                    self.next_probe = Instant::now() + Duration::from_secs(1);
                }
            }
        } else if Instant::now() >= self.next_probe {
            let endpoint = endpoint.clone();
            let (tx, rx) = mpsc::channel();
            self.probe = Some(rx);
            thread::spawn(move || {
                let _ = tx.send(endpoint.ready());
            });
        }
    }

    pub fn poll(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some(checking) = self.checking.take() {
            match checking.try_recv() {
                Err(TryRecvError::Empty) => self.checking = Some(checking),
                result => {
                    let launch = result
                        .unwrap_or_else(|_| Err("Model inspection stopped.".into()))
                        .and_then(|(cmd, endpoint)| self.launch_server(cmd, endpoint));
                    if let Err(message) = launch {
                        events.push(Event::Finished(Kind::Server, false, message));
                    }
                }
            }
        }
        self.tasks
            .retain(|&kind, task| !task.poll(kind, &mut events));
        if self
            .tasks
            .get(&Kind::Server)
            .is_some_and(|task| task.status.is_none() && task.stopping.is_none())
        {
            self.check_ready(&mut events);
        } else if self.endpoint.is_some() {
            self.stop(Kind::Server);
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        std::env::current_dir().unwrap()
    }

    fn drive(engine: &mut Engine, until: impl Fn(&Engine) -> bool) -> Vec<Event> {
        let start = Instant::now();
        let mut events = Vec::new();
        while !until(engine) {
            events.extend(engine.poll());
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "timed out: {events:?}"
            );
            thread::sleep(Duration::from_millis(10));
        }
        events
    }

    fn args(command: Command) -> Vec<String> {
        command
            .get_args()
            .map(|value| value.to_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn cli_arguments_are_literal_and_plan_cannot_promote() {
        let mut run = Run {
            recipe: std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .to_string(),
            model: "a checkpoint; echo bad".into(),
            data: "--agent".into(),
            output_root: "output one".into(),
            cache_dir: "cache".into(),
            holdout_data: "new".into(),
            holdout_ledger: "ledger".into(),
            tiers: vec!["RQ1".into(), "RQ8".into()],
            rounds: 4,
            confirm: true,
            offline: true,
            ..Default::default()
        };
        let study = run_command(&root(), &run, true).unwrap();
        assert_eq!(study.get_program(), "uv");
        let study = args(study);
        assert_eq!(&study[..4], ["run", "--no-sync", "rotquant", "study"]);
        assert!(study.contains(&"--model=a checkpoint; echo bad".into()));
        assert!(study.contains(&"--data=--agent".into()));
        assert_eq!(
            &study[study.len() - 6..],
            [
                "--offline",
                "--tiers",
                "RQ1,RQ8",
                "--rounds",
                "4",
                "--confirm"
            ]
        );
        let plan = args(run_command(&root(), &run, false).unwrap());
        assert_eq!(plan[3], "recipe");
        assert!(plan.contains(&"--plan-only".into()));
        assert!(!plan.contains(&"--confirm".into()));
        run.tiers.push("RQ8".into());
        assert!(run_command(&root(), &run, true).is_err());
        run.tiers = vec!["RQ7".into()];
        assert!(run_command(&root(), &run, true).is_err());
        run.tiers = vec!["RQ1".into()];
        run.rounds = 0;
        assert!(run_command(&root(), &run, true).is_err());
    }

    fn remote_run() -> Run {
        Run {
            recipe: std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            data: "development.jsonl".into(),
            model: "Qwen/Qwen2.5-0.5B".into(),
            holdout_data: "fresh".into(),
            holdout_ledger: "history.sqlite".into(),
            output_root: "local results".into(),
            cache_dir: "/private/unused".into(),
            tiers: vec!["RQ1".into(), "RQ4".into()],
            rounds: 3,
            offline: true,
            confirm: true,
            colab: Colab {
                enabled: true,
                ..Default::default()
            },
        }
    }

    #[test]
    fn colab_session_requires_a_name_and_never_allocates_implicitly() {
        let mut run = remote_run();
        for invalid in ["", "  ", "--new-gpu", "a\nb"] {
            run.colab.session = invalid.into();
            assert!(run_command(&root(), &run, true).is_err());
        }
        run.colab.session = "rotquant-01".into();
        let flags = args(run_command(&root(), &run, true).unwrap());
        assert_eq!(
            &flags[..6],
            ["run", "--no-sync", "python", "-m", "rotquant.colab", "run"]
        );
        assert_eq!(
            &flags[7..],
            [
                "--session",
                "rotquant-01",
                "--model=Qwen/Qwen2.5-0.5B",
                "--data=development.jsonl",
                "--holdout-data=fresh",
                "--output-root=local results",
                "--holdout-ledger=history.sqlite",
                "--tiers",
                "RQ1,RQ4",
                "--rounds",
                "3",
                "--confirm"
            ]
        );
        run.confirm = false;
        let flags = args(run_command(&root(), &run, true).unwrap());
        assert!(flags.iter().all(|v| !v.starts_with("--holdout-data")));
        assert!(flags.contains(&"--holdout-ledger=history.sqlite".to_owned()));
    }

    #[test]
    fn colab_mounted_model_is_exclusive_offline_and_only_needs_data_for_studies() {
        let mut run = remote_run();
        run.colab.session = "existing".into();
        run.colab.volume = Volume::Drive;
        run.colab.upload_model = true;
        run.use_volume_model(true);
        assert!(!run.colab.upload_model && run.model.is_empty());
        assert!(run_command(&root(), &run, false).is_err());
        run.colab.volume_model = Some("Qwen3.5-4B_seed0".into());
        assert_eq!(
            run.volume_model_path().unwrap(),
            Some(format!("{DRIVE}/models/Qwen3.5-4B_seed0"))
        );
        for study in [true, false] {
            let argv = args(run_command(&root(), &run, study).unwrap());
            assert!(argv.windows(2).any(|p| p == ["--volume", DRIVE]));
            assert!(
                argv.windows(2)
                    .any(|p| p == ["--volume-model", "Qwen3.5-4B_seed0"])
            );
            assert!(argv.iter().any(|p| p == "--offline"));
            assert_eq!(argv.iter().any(|p| p == "--plan-only"), !study);
            assert!(
                !argv
                    .iter()
                    .any(|p| p.starts_with("--model") || p == "--upload-model")
            );
        }
        run.data.clear();
        assert!(
            run_command(&root(), &run, true)
                .unwrap_err()
                .contains("development")
        );
        assert!(run_command(&root(), &run, false).is_ok());
        run.use_volume_model(false);
        assert_eq!(run.model, "Qwen/Qwen2.5-0.5B");
        assert!(!run.colab.upload_model);
        let flags = args(run_command(&root(), &run, false).unwrap());
        assert!(flags.iter().any(|s| s == "--model=Qwen/Qwen2.5-0.5B"));
        assert!(
            !flags
                .iter()
                .any(|s| s == "--volume-model" || s == "--offline")
        );
    }

    #[test]
    fn colab_mounted_model_refuses_missing_mount_ambiguous_source_or_bad_name() {
        let mut run = remote_run();
        run.colab.session = "existing".into();
        run.use_volume_model(true);
        run.colab.volume_model = Some("model".into());
        assert!(run_command(&root(), &run, true).is_err());
        run.colab.volume = Volume::Custom("/mnt/drive/data".into());
        for bad in [
            "",
            " ",
            ".hidden",
            "-flag",
            "../file",
            "a/b",
            "a b",
            "dir\\name",
            "π",
            "a\n",
            &"a".repeat(97),
        ] {
            run.colab.volume_model = Some(bad.into());
            assert!(run_command(&root(), &run, true).is_err(), "{bad}");
        }
        run.colab.volume_model = Some("a".repeat(96));
        assert!(run_command(&root(), &run, true).is_ok());
        run.colab.upload_model = true;
        assert!(run_command(&root(), &run, true).is_err());
        run.colab.upload_model = false;
        run.model = "org/base".into();
        assert!(run_command(&root(), &run, true).is_err());
        run.model.clear();
        run.colab.new_gpu = Some("T4");
        assert!(run_command(&root(), &run, false).is_err());
    }

    #[test]
    fn colab_storage_checks_and_runs_never_mount_implicitly() {
        let mut run = remote_run();
        run.colab.session = "existing".into();
        let check = args(storage_command(&run.colab, false).unwrap());
        assert_eq!(
            check,
            [
                "run",
                "--no-sync",
                "python",
                "-m",
                "rotquant.colab",
                "storage",
                "--session",
                "existing"
            ]
        );
        assert!(storage_command(&run.colab, true).is_err());
        run.colab.volume = Volume::Drive;
        let mount = args(storage_command(&run.colab, true).unwrap());
        assert_eq!(
            &mount[8..],
            ["--volume", DRIVE, "--mount-drive", "--interactive"]
        );
        for target in [
            DRIVE,
            "/content/drive/Shareddrives/My team/rotquant",
            "/mnt/data/session one",
        ] {
            if target != DRIVE {
                run.colab.volume = Volume::Custom(target.into());
                assert!(storage_command(&run.colab, true).is_err());
            }
            for cmd in [
                storage_command(&run.colab, false),
                run_command(&root(), &run, true),
                run_command(&root(), &run, false),
            ] {
                let argv = args(cmd.unwrap());
                assert!(argv.windows(2).any(|p| p == ["--volume", target]));
                assert!(!argv.iter().any(|arg| matches!(
                    arg.as_str(),
                    "--new-gpu" | "--mount-drive" | "--interactive" | "--restore-session"
                )));
            }
        }
    }

    #[test]
    fn colab_storage_events_do_not_replace_study_or_agent_results() {
        let (tx, rx) = mpsc::sync_channel(2);
        result(
            b"Checking\n{\"session\":\"first\"}\n".as_slice(),
            Kind::Storage,
            &tx,
        )
        .unwrap();
        assert!(matches!(
            rx.recv(),
            Ok(Notice::Send(Event::Log(Kind::Storage, _)))
        ));
        assert!(
            matches!(rx.recv(), Ok(Notice::Send(Event::Storage(v))) if v["session"] == "first")
        );
    }

    #[test]
    fn colab_volumes_require_a_subfolder_and_existing_runtime() {
        let mut run = remote_run();
        run.colab.session = "session".into();
        for bad in [
            "",
            "relative",
            "/etc/foo/data",
            "/content",
            "/mnt/data",
            "/mnt/data/",
            "/mnt/../save",
            "/mnt/data/./save",
            "/content/drive//save",
            "/mnt/data/a\\b",
            "/mnt/data/a\nb",
            "/mnt/ folder/save",
            "/mnt/data /save",
            &format!("/mnt/data/{}", "a".repeat(503)),
        ] {
            run.colab.volume = Volume::Custom(bad.into());
            assert!(storage_command(&run.colab, false).is_err(), "{bad}");
            assert!(run_command(&root(), &run, true).is_err(), "{bad}");
        }
        run.colab.volume = Volume::Drive;
        run.colab.new_gpu = Some("T4");
        assert!(storage_command(&run.colab, true).is_err());
        assert!(storage_command(&run.colab, false).is_err());
        assert!(run_command(&root(), &run, true).is_err());
        assert!(restore_command(&std::env::current_exe().unwrap(), &run.colab).is_err());
        run.colab.enabled = false;
        assert!(
            !args(run_command(&root(), &run, true).unwrap())
                .iter()
                .any(|a| a == "--volume")
        );
    }

    #[test]
    fn colab_archive_restore_only_adds_an_explicit_session_to_resume() {
        let mut cloud = remote_run().colab;
        let path = std::env::current_exe().unwrap();
        cloud.weights = true;
        cloud.volume = Volume::Drive;
        for bad in ["", "a b", "--new-gpu", "a;exit", "a\nb"] {
            cloud.session = bad.into();
            assert!(restore_command(&path, &cloud).is_err());
            assert!(storage_command(&cloud, true).is_err());
        }
        cloud.session = "replacement".into();
        let mut expected = args(reconnect_command(&path, true).unwrap());
        expected.extend(["--restore-session".to_owned(), "replacement".to_owned()]);
        assert_eq!(args(restore_command(&path, &cloud).unwrap()), expected);
    }

    #[test]
    fn colab_mount_uses_quoted_absolute_paths_and_no_user_shell_syntax() {
        let mut cloud = remote_run().colab;
        cloud.session = "first.1".into();
        cloud.volume = Volume::Drive;
        let line = mount_line(
            Path::new("/tmp/Team's project"),
            Path::new("/tmp/bin $(uname)/uv"),
            &cloud,
        )
        .unwrap();
        assert!(line.starts_with("cd -- '/tmp/Team'\\''s project' && PATH='/tmp/bin $(uname)':\"$PATH\" '/tmp/bin $(uname)/uv' "));
        assert!(line.contains("'--session' 'first.1'"));
        assert!(line.ends_with("'--mount-drive' '--interactive'"));
        assert!(mount_line(Path::new("/tmp/a\nb"), Path::new("uv"), &cloud).is_err());
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::PermissionsExt;
            let file = terminal_file(&line).unwrap();
            let script = std::fs::read_to_string(&file).unwrap();
            let mode = file.metadata().unwrap().permissions().mode() & 0o777;
            std::fs::remove_file(file).unwrap();
            assert_eq!(mode, 0o700);
            assert_eq!(
                script,
                format!("#!/bin/bash\n/bin/rm -f -- \"$0\"\n{line}\n")
            );
        }
    }

    #[test]
    fn colab_gpu_and_model_transfer_are_separate_choices() {
        let mut run = remote_run();
        run.colab.session = "old-session".into();
        run.model = root().to_string_lossy().into_owned();
        run.colab.new_gpu = Some("T4");
        assert!(
            run_command(&root(), &run, true)
                .unwrap_err()
                .contains("upload")
        );
        run.colab.upload_model = true;
        run.colab.weights = true;
        run.colab.offline = true;
        for gpu in GPUS {
            run.colab.new_gpu = Some(gpu);
            let study = args(run_command(&root(), &run, true).unwrap());
            assert_eq!(&study[7..9], ["--new-gpu", gpu]);
            for option in ["--upload-model", "--weights", "--offline"] {
                assert!(study.iter().any(|v| v == option));
            }
            assert!(
                study
                    .iter()
                    .all(|v| v != "--session" && !v.starts_with("--cache-dir"))
            );
            let plan = args(run_command(&root(), &run, false).unwrap());
            assert!(plan.iter().any(|v| v == "--plan-only"));
            assert!(
                plan.iter().all(|v| v != "--confirm"
                    && v != "--weights"
                    && !v.starts_with("--holdout-data"))
            );
        }
        run.colab.new_gpu = Some("unknown");
        assert!(run_command(&root(), &run, true).is_err());
        run.colab.enabled = false;
        let local = args(run_command(&root(), &run, true).unwrap());
        assert_eq!(&local[..4], ["run", "--no-sync", "rotquant", "study"]);
        assert!(
            local
                .iter()
                .all(|v| !matches!(v.as_str(), "--weights" | "--upload-model" | "--new-gpu"))
        );
    }

    #[test]
    fn reconnect_only_uses_the_saved_receipt_and_optional_download_flag() {
        let receipt = std::env::current_exe().unwrap();
        let plain = args(reconnect_command(&receipt, false).unwrap());
        assert_eq!(
            &plain[..],
            [
                "run",
                "--no-sync",
                "python",
                "-m",
                "rotquant.colab",
                "resume",
                receipt.to_str().unwrap()
            ]
        );
        let download = args(reconnect_command(&receipt, true).unwrap());
        assert_eq!(&download[..plain.len()], plain.as_slice());
        assert_eq!(&download[plain.len()..], ["--weights"]);
        assert!(reconnect_command(&root(), false).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn detaching_stops_only_the_local_colab_client() {
        let mut engine = Engine::new(root());
        engine.launch_job(sleeping(), true).unwrap();
        engine.launch(Kind::Server, sleeping(), None).unwrap();
        assert!(engine.remote_job());
        engine.stop(Kind::Job);
        assert!(engine.tasks[&Kind::Job].stopping.is_none());
        engine.tasks.get_mut(&Kind::Job).unwrap().receipt = Some(root().join("receipt.json"));
        engine.stop(Kind::Job);
        let events = drive(&mut engine, |e| !e.active(Kind::Job));
        assert!(
            matches!(&events[..],[Event::Finished(Kind::Job,true,s)] if s.contains("Detached"))
        );
        assert!(!engine.remote_job());
        assert!(
            engine
                .tasks
                .get_mut(&Kind::Server)
                .unwrap()
                .child
                .try_wait()
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn retained_server_preserves_verification_alias_and_low_reasoning() {
        let catalogue: Value =
            serde_json::from_str(include_str!("../../docs/catalogue/manifest.json")).unwrap();
        for model in ["12gb", "15gb"] {
            let endpoint = Endpoint {
                alias: format!("rotquant-qwen4-{model}"),
                port: 8137,
            };
            let download = server_command(model, &endpoint, 16_384, None, None).unwrap();
            assert_eq!(download.get_program(), "bash");
            assert_eq!(
                args(download),
                [
                    "./run.sh",
                    "--model",
                    model,
                    "--api-only",
                    "--no-open",
                    "--ctx-size",
                    "16384",
                    "--port",
                    "8137"
                ]
            );
            let folder = PathBuf::from("/Volumes/Model Storage/model");
            let server = PathBuf::from("/opt/rotquant/llama-server");
            assert!(server_command(model, &endpoint, 8192, Some(folder.clone()), None).is_err());
            let local =
                server_command(model, &endpoint, 32_768, Some(folder), Some(server)).unwrap();
            let receipt = catalogue["rows"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| {
                    r["download"]
                        .as_str()
                        .unwrap()
                        .to_ascii_lowercase()
                        .contains(model)
                })
                .unwrap();
            assert_eq!(local.get_program(), "uv");
            assert_eq!(
                args(local),
                [
                    "run",
                    "--no-sync",
                    "python",
                    "-m",
                    "scripts.qwen4_hybrid",
                    "serve",
                    "--model",
                    "/Volumes/Model Storage/model",
                    "--digest",
                    receipt["manifest_sha256"].as_str().unwrap(),
                    "--server",
                    "/opt/rotquant/llama-server",
                    "--alias",
                    &endpoint.alias,
                    "--decode-threads",
                    "2",
                    "--reasoning-budget",
                    "512",
                    "--ctx-size",
                    "32768",
                    "--port",
                    "8137",
                ]
            );
        }
    }

    #[test]
    fn streamed_reasoning_is_separate_from_answers_usage_and_timing() {
        let (tx, rx) = mpsc::sync_channel(8);
        let chunks = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\",\"reasoning\":\"duplicate\"}}]}\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\" more\",\"content\":\"answer\"}}],\"usage\":null}\n",
            "data: {\"timings\":{\"predicted_per_second\":26.75},\"choices\":[]}\n",
            "data: {\"usage\":{\"completion_tokens\":28},\"choices\":[]}\n",
            "data: [DONE]\n"
        );
        stream(chunks.as_bytes(), &tx, Instant::now()).unwrap();
        drop(tx);
        assert!(matches!(rx.recv().unwrap(), Notice::Send(Event::Reasoning(s)) if s=="thinking"));
        assert!(matches!(rx.recv().unwrap(), Notice::Send(Event::Reasoning(s)) if s==" more"));
        assert!(matches!(rx.recv().unwrap(), Notice::Send(Event::Delta(s)) if s=="answer"));
        assert!(
            matches!(rx.recv().unwrap(), Notice::Send(Event::Usage(data))
            if data["timings"]["predicted_per_second"]==26.75 && data["usage"]["completion_tokens"]==28
                && data["client"]["first_answer_ms"].is_number()
                && data["client"]["first_answer_ms"].as_f64() >= data["client"]["first_delta_ms"].as_f64()
                && data["client"]["elapsed_ms"].as_f64() >= data["client"]["first_answer_ms"].as_f64()
                && !data.to_string().contains("thinking"))
        );
        assert!(matches!(rx.recv().unwrap(), Notice::StreamEnd));
    }

    #[test]
    fn stream_guard_tracks_thinking_and_answer_separately() {
        let (tx, rx) = mpsc::sync_channel(16);
        let phrase = "requests, json, os, asyncio, jwt, ";
        let line = |field: &str| {
            let delta = json!({"choices":[{"delta":{(field):phrase.repeat(5)}}]});
            format!("data: {delta}\n")
        };
        let mut chunks = line("reasoning_content") + &line("content");
        chunks.push_str("data: [DONE]\n");
        stream(chunks.as_bytes(), &tx, Instant::now()).unwrap();
        assert!(matches!(
            rx.try_recv().unwrap(),
            Notice::Send(Event::Reasoning(_))
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            Notice::Send(Event::Delta(_))
        ));
        assert!(matches!(
            rx.try_recv().unwrap(),
            Notice::Send(Event::Usage(_))
        ));
        assert!(matches!(rx.try_recv().unwrap(), Notice::StreamEnd));

        for field in ["content", "reasoning_content"] {
            let chunks = line(field).repeat(5) + "data: [DONE]\n";
            let err = stream(chunks.as_bytes(), &tx, Instant::now()).unwrap_err();
            assert_eq!(err.to_string(), REPETITION_STOP);
            let mut captured = String::new();
            for notice in rx.try_iter() {
                match notice {
                    Notice::Send(Event::Reasoning(s)) if field == "reasoning_content" => {
                        captured.push_str(&s)
                    }
                    Notice::Send(Event::Delta(s)) if field == "content" => captured.push_str(&s),
                    _ => panic!("Interrupted reply must not report completion or usage"),
                }
            }
            assert_eq!(captured, phrase.repeat(8));
        }
    }

    #[cfg(unix)]
    #[test]
    fn stream_repetition_closes_a_stalled_client_and_leaves_server_running() {
        let mut engine = Engine::new(root());
        engine.launch(Kind::Server, sleeping(), None).unwrap();
        let line = json!({"choices":[{"delta":{"content":"requests, json, os, asyncio, jwt, ".repeat(32)}}]});
        let mut stalled = Command::new("sh");
        stalled.args(["-c", "cat; exec sleep 25"]);
        engine
            .launch(
                Kind::Chat,
                stalled,
                Some(format!("data: {line}\n").into_bytes()),
            )
            .unwrap();
        let events = drive(&mut engine, |e| !e.active(Kind::Chat));
        assert!(matches!(&events[..],
            [Event::Delta(_), Event::Finished(Kind::Chat, false, reason)]
            if reason == REPETITION_STOP
        ));
        assert!(
            engine
                .tasks
                .get_mut(&Kind::Server)
                .unwrap()
                .child
                .try_wait()
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn stream_requires_answer_and_completion_marker() {
        let (tx, rx) = mpsc::sync_channel(8);
        let line = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n";
        assert!(stream(line.as_bytes(), &tx, Instant::now()).is_err());
        assert!(matches!(rx.try_recv().unwrap(),Notice::Send(Event::Delta(x)) if x=="partial"));
        let only_thinking =
            "data: {\"choices\":[{\"delta\":{\"reasoning\":\"partial\"}}]}\n\ndata: [DONE]\n";
        let err = stream(only_thinking.as_bytes(), &tx, Instant::now()).unwrap_err();
        assert!(err.to_string().contains("no answer text"));
        assert!(matches!(rx.try_recv().unwrap(),Notice::Send(Event::Reasoning(x)) if x=="partial"));
        assert!(rx.try_recv().is_err());
        assert!(stream("data: [DONE]\n".as_bytes(), &tx, Instant::now()).is_err());
        assert!(stream("data: invalid\n".as_bytes(), &tx, Instant::now()).is_err());
        let err = stream(
            r#"{"error":{"message":"context full"}}"#.as_bytes(),
            &tx,
            Instant::now(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("context full"));
    }

    #[test]
    fn generic_profile_does_not_inherit_hybrid_controls() {
        let endpoint = Endpoint {
            alias: "test-model".into(),
            port: 8128,
        };
        let args = args(generic_command(
            Path::new("llama-server"),
            Path::new("/models/My local.gguf"),
            512,
            &endpoint,
        ));
        for (key, expected) in [
            ("--ctx-size", "512"),
            ("--host", "127.0.0.1"),
            ("--alias", "test-model"),
            ("--model", "/models/My local.gguf"),
        ] {
            assert_eq!(
                args[args.iter().position(|s| s == key).unwrap() + 1],
                expected
            );
        }
        assert!(
            !args
                .iter()
                .any(|s| s.contains("reasoning") || s.contains("qwen"))
        );
        let mut request =
            crate::chat::Profile::default().request(&[json!({"role":"user","content":"hi"})], 512);
        crate::chat::use_native_template(&mut request);
        assert_eq!(request["messages"][0]["content"], "hi");
        assert!(request["temperature"].is_number());
        assert!(
            !request
                .as_object()
                .unwrap()
                .keys()
                .any(|k| k.contains("reasoning") || k.contains("template"))
        );
    }

    #[test]
    fn stopped_inspection_cannot_launch_a_late_model() {
        let mut engine = Engine::new(root());
        let (tx, rx) = mpsc::channel();
        engine.checking = Some(rx);
        assert!(engine.active(Kind::Server));
        engine.stop(Kind::Server);
        assert!(
            tx.send(Ok((
                Command::new("unreachable"),
                Endpoint {
                    port: 8128,
                    alias: "never".to_string()
                }
            )))
            .is_err()
        );
        assert!(
            matches!(engine.poll().as_slice(),[Event::Finished(Kind::Server,false,msg)] if msg=="Stopped")
        );
        assert!(!engine.active(Kind::Server));
    }

    #[test]
    #[ignore = "Needs a prepared deterministic GGUF and a local llama-server"]
    fn local_gguf_chat() {
        let repo = root().parent().unwrap().to_owned();
        let path = PathBuf::from(std::env::var_os("ROTQUANT_TEST_GGUF").unwrap());
        let tmp =
            std::env::temp_dir().join(format!("rotquant-library-smoke-{}", std::process::id()));
        std::fs::create_dir(&tmp).unwrap();
        let registry = tmp.join("library.json");
        let mut library = crate::library::Library::open(registry.clone());
        let id = library.add(&path).unwrap();
        let mut engine = Engine::new(repo);
        let entry = library.get(&id).unwrap();
        assert_eq!(entry.info.architecture, "llama");
        assert_eq!(entry.info.context, Some(512));
        assert!(engine.start_gguf(entry, 1024).is_err());
        engine.start_gguf(entry, 512).unwrap();
        let mut answer = String::new();
        let mut sent = false;
        let start = Instant::now();
        loop {
            for event in engine.poll() {
                match event {
                    Event::Ready(_) => {
                        let mut request = crate::chat::Profile::default()
                            .request(&[json!({"role":"user","content":"Hello"})], 512);
                        crate::chat::use_native_template(&mut request);
                        request["temperature"] = json!(0);
                        request["max_tokens"] = json!(8);
                        engine.chat(request).unwrap();
                        sent = true;
                    }
                    Event::Log(Kind::Server, line)
                        if line.contains("error") || line.contains("failed") =>
                    {
                        println!("{line}")
                    }
                    Event::Finished(Kind::Chat, ok, why) => {
                        assert!(ok, "{why}");
                        engine.stop(Kind::Server);
                    }
                    Event::Delta(s) => answer.push_str(&s),
                    Event::Finished(Kind::Server, _, why) if !sent => {
                        panic!("failed to load: {why}")
                    }
                    _ => {}
                }
            }
            if !engine.active(Kind::Server) && !engine.active(Kind::Chat) {
                break;
            }
            assert!(start.elapsed().as_secs() < 75, "local GGUF timeout");
            thread::sleep(Duration::from_millis(30));
        }
        library.forget(&id).unwrap();
        assert!(path.exists());
        std::fs::remove_file(registry).unwrap();
        std::fs::remove_dir(tmp).unwrap();
        println!("Llama reply {answer:?}");
        assert_eq!(answer.trim(), "OK");
    }

    #[test]
    fn colliding_port_is_skipped_and_arbitrary_models_are_rejected() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert_ne!(free_port(port).unwrap(), port);
        let mut engine = Engine::new(root());
        assert!(engine.start_server_with_context("12gb;true", 8192).is_err());
        for invalid in [0, 1023, 131_073, u32::MAX] {
            assert!(engine.start_server_with_context("12gb", invalid).is_err());
        }
        assert!(
            engine
                .chat(json!({"messages":[{"role":"user","content":"abc"}]}))
                .is_err()
        );
        assert!(!engine.active(Kind::Server));
    }

    #[cfg(unix)]
    #[test]
    fn nonblocking_job_captures_result_before_exit() {
        let mut engine = Engine::new(root());
        let bytes = b"loading\n{\n  \"status\": \"passed\"\n}\n";
        engine
            .launch(Kind::Job, Command::new("cat"), Some(bytes.to_vec()))
            .unwrap();
        let events = drive(&mut engine, |e| !e.active(Kind::Job));
        assert!(matches!(&events[..],
            [Event::Log(Kind::Job,s),Event::Result(v),Event::Finished(Kind::Job,true,_)]
            if s=="loading" && v["status"]=="passed"
        ));
    }

    #[cfg(unix)]
    fn sleeping() -> Command {
        let mut cmd = Command::new("sleep");
        cmd.arg("25");
        cmd
    }

    #[cfg(unix)]
    #[test]
    fn stops_only_owned_job_then_reaps_on_drop() {
        let mut engine = Engine::new(root());
        engine.launch(Kind::Job, sleeping(), None).unwrap();
        engine.launch(Kind::Server, sleeping(), None).unwrap();
        let server = engine.tasks[&Kind::Server].child.id();
        assert!(engine.launch(Kind::Job, sleeping(), None).is_err());
        engine.stop(Kind::Job);
        engine.stop(Kind::Job);
        let events = drive(&mut engine, |e| !e.active(Kind::Job));
        assert!(matches!(&events[..],[Event::Finished(Kind::Job,false,msg)] if msg=="Stopped"));
        assert!(
            engine
                .tasks
                .get_mut(&Kind::Server)
                .unwrap()
                .child
                .try_wait()
                .unwrap()
                .is_none()
        );
        drop(engine);
        // SAFETY: Signal zero performs a liveness check and sends no signal.
        assert_eq!(unsafe { libc::kill(server as i32, 0) }, -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
    }

    #[cfg(unix)]
    #[test]
    fn loopback_model_identity_then_streamed_answer() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            for (path, body) in [
                ("GET /health ", r#"{"status":"ok"}"#),
                (
                    "GET /v1/models ",
                    r#"{"data":[{"id":"rotquant-qwen4-12gb"}]}"#,
                ),
                (
                    "POST /v1/chat/completions ",
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"internal\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    ),
                ),
            ] {
                let (mut conn, _) = listener.accept().unwrap();
                conn.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                let mut reader = BufReader::new(&conn);
                let mut first = String::new();
                reader.read_line(&mut first).unwrap();
                assert!(first.starts_with(path), "{first}");
                let mut size = 0;
                loop {
                    let mut line = String::new();
                    assert!(reader.read_line(&mut line).unwrap() > 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        size = n.trim().parse::<usize>().unwrap();
                    }
                }
                if path.starts_with("POST") {
                    let mut data = vec![0u8; size];
                    reader.read_exact(&mut data).unwrap();
                    let message: Value = serde_json::from_slice(&data).unwrap();
                    assert_eq!(message["model"], "rotquant-qwen4-12gb");
                    assert_eq!(message["stream"], true);
                    assert_eq!(message["stream_options"]["include_usage"], true);
                    assert_eq!(
                        message["messages"],
                        json!([{"role":"user","content":"say 'hello'"}])
                    );
                    assert_eq!(message["reasoning_budget_tokens"], 512);
                    assert_eq!(message["dry_multiplier"], 0.8);
                    assert!(!message.to_string().contains("prior thoughts"));
                }
                write!(
                    conn,
                    "HTTP/1.0 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            }
        });
        let mut engine = Engine::new(root());
        engine.launch(Kind::Server, sleeping(), None).unwrap();
        let endpoint = Endpoint {
            port,
            alias: "rotquant-qwen4-12gb".into(),
        };
        let expected = endpoint.base();
        engine.endpoint = Some(endpoint);
        let events = drive(&mut engine, |e| e.ready());
        assert!(matches!(&events[..],[Event::Ready(url)] if url==&expected));
        let mut request=crate::chat::Profile::default().request(&[
            json!({"role":"user","content":"say 'hello'"}),
            json!({"role":"assistant","content":"loop","_thinking":"prior thoughts","_loop":true}),
            json!({"role":"user","content":"say 'hello'","_retry":true}),
        ],8192);
        crate::chat_retry::protect(&mut request);
        engine.chat(request).unwrap();
        let events = drive(&mut engine, |e| !e.active(Kind::Chat));
        assert!(
            matches!(&events[..],[Event::Reasoning(thought), Event::Delta(a),Event::Delta(b), Event::Usage(details), Event::Finished(Kind::Chat,true,_)]
                if thought=="internal" && a=="hello " && b=="world"
                && details["client"]["first_answer_ms"].is_number()
                && details["usage"].is_null() && details["timings"].is_null()),
            "{events:?}"
        );
        server.join().unwrap();
        engine.stop(Kind::Server);
        assert!(!engine.ready());
    }
}
